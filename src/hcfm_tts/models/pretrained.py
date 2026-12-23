from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
import torch
from torch import nn


@dataclass
class BackboneLoadReport:
    loaded: int
    skipped: int
    source: str
    loaded_parameter_keys: tuple[str, ...] = ()
    remapped_parameter_keys: tuple[str, ...] = ()


def _remap_text_embedding(
    source_weights: torch.Tensor,
    target_weights: torch.Tensor,
    source_vocab: Mapping[str, int],
    target_vocab: Mapping[str, int],
) -> torch.Tensor:
    if source_weights.ndim != 2 or target_weights.ndim != 2:
        raise ValueError("Text embedding weights must be two-dimensional.")
    if source_weights.shape[0] != len(source_vocab) + 1:
        raise ValueError("X-Voice text embedding size does not match its vocabulary.")
    if target_weights.shape[0] != len(target_vocab) + 1:
        raise ValueError("HCFM text embedding size does not match its vocabulary.")
    if source_weights.shape[1] != target_weights.shape[1]:
        raise ValueError("X-Voice and HCFM text embedding dimensions do not match.")
    if set(source_vocab.values()) != set(range(len(source_vocab))):
        raise ValueError("X-Voice vocabulary IDs must be contiguous and zero-based.")
    if set(target_vocab.values()) != set(range(len(target_vocab))):
        raise ValueError("Custom vocabulary IDs must be contiguous and zero-based.")

    # X-Voice shifts token IDs by one in TextEmbedding.forward() to reserve row 0
    # as its filler embedding. Keep that row and map token IDs at offset +1.
    remapped = target_weights.clone()
    remapped[0] = source_weights[0].to(device=remapped.device, dtype=remapped.dtype)
    shared_tokens = source_vocab.keys() & target_vocab.keys()
    source_ids = [source_vocab[token] + 1 for token in shared_tokens]
    target_ids = [target_vocab[token] + 1 for token in shared_tokens]
    if shared_tokens:
        remapped[target_ids] = source_weights[source_ids].to(
            device=remapped.device, dtype=remapped.dtype
        )
    return remapped


def _remap_language_embedding(
    source_weights: torch.Tensor,
    target_weights: torch.Tensor,
    source_languages: list[str] | tuple[str, ...],
    target_languages: list[str] | tuple[str, ...],
) -> torch.Tensor:
    """Copy language rows by language code and preserve the unknown-language row."""
    if source_weights.ndim != 2 or target_weights.ndim != 2:
        raise ValueError("Language embedding weights must be two-dimensional.")
    if source_weights.shape[0] != len(source_languages) + 1:
        raise ValueError("Source language embedding size does not match source language IDs.")
    if target_weights.shape[0] != len(target_languages) + 1:
        raise ValueError("Target language embedding size does not match target language IDs.")
    if source_weights.shape[1] != target_weights.shape[1]:
        raise ValueError("Source and target language embedding dimensions do not match.")
    if len(set(source_languages)) != len(source_languages) or len(set(target_languages)) != len(target_languages):
        raise ValueError("Language lists must not contain duplicates.")
    remapped = target_weights.clone()
    source_ids = {lang: index for index, lang in enumerate(source_languages)}
    target_ids = {lang: index for index, lang in enumerate(target_languages)}
    for lang in source_ids.keys() & target_ids.keys():
        remapped[target_ids[lang]] = source_weights[source_ids[lang]].to(
            device=remapped.device, dtype=remapped.dtype
        )
    remapped[-1] = source_weights[-1].to(device=remapped.device, dtype=remapped.dtype)
    return remapped


def load_xvoice_dit_weights(
    model: nn.Module,
    repo: str,
    filename: str,
    revision: str = "main",
    vocab_mapping: tuple[Mapping[str, int], Mapping[str, int]] | None = None,
    language_mapping: tuple[list[str] | tuple[str, ...], list[str] | tuple[str, ...]] | None = None,
    partially_loaded_keys: tuple[str, ...] = (),
) -> BackboneLoadReport:
    """Transfer exact name/shape-compatible parameters from an X-Voice checkpoint."""
    path = hf_hub_download(repo_id=repo, filename=filename, revision=revision)
    state = load_file(path, device="cpu")
    for wrapper in ("model", "state_dict", "ema_model"):
        if wrapper in state and isinstance(state[wrapper], dict):
            state = state[wrapper]
            break

    target = model.state_dict()
    parameter_keys = set(dict(model.named_parameters()))
    compatible = {}
    loaded_parameter_keys = []
    remapped_parameter_keys = []
    for original_key, value in state.items():
        key = original_key
        changed = True
        while changed:
            changed = False
            for prefix in ("module.", "model.", "ema_model.", "transformer."):
                if key.startswith(prefix):
                    key = key[len(prefix):]
                    changed = True
        if (
            key == "text_embed.text_embed.weight"
            and key in target
            and vocab_mapping is not None
        ):
            compatible[key] = _remap_text_embedding(
                value, target[key], vocab_mapping[0], vocab_mapping[1]
            )
            if key in parameter_keys:
                remapped_parameter_keys.append(key)
            continue
        if key in {"lang_embed.weight", "text_embed.lang_embed.weight"} and key in target and language_mapping is not None:
            compatible[key] = _remap_language_embedding(
                value, target[key], language_mapping[0], language_mapping[1]
            )
            if key in parameter_keys:
                remapped_parameter_keys.append(key)
            continue
        if key in target and target[key].shape == value.shape:
            compatible[key] = value
            if key in parameter_keys and key not in partially_loaded_keys:
                loaded_parameter_keys.append(key)

    model.load_state_dict(compatible, strict=False)
    return BackboneLoadReport(
        len(compatible),
        len(state) - len(compatible),
        path,
        tuple(loaded_parameter_keys),
        tuple(remapped_parameter_keys),
    )


def load_hcfm_checkpoint_weights(
    model: nn.Module,
    checkpoint: Mapping[str, object],
    target_vocab: Mapping[str, int],
    target_languages: list[str] | tuple[str, ...] | None,
    target_vocab_sha256: str | None = None,
) -> tuple[str, ...]:
    """Load an HCFM checkpoint, remapping vocabulary/language rows by identity."""
    source_model = checkpoint.get("model")
    config = checkpoint.get("config")
    source_cfg = config.get("model", {}) if isinstance(config, Mapping) else {}
    if not isinstance(source_model, Mapping) or not isinstance(source_cfg, Mapping):
        raise ValueError("Checkpoint is missing model weights or model config metadata.")
    source_tokens = source_cfg.get("xvoice_hf_vocab_tokens")
    source_languages = source_cfg.get("languages")
    if not isinstance(source_tokens, list):
        if source_cfg.get("xvoice_hf_vocab_sha256") != target_vocab_sha256:
            raise ValueError(
                "This checkpoint does not record its vocabulary tokens and cannot safely "
                "initialize a stage with a different vocabulary. Resume it with its original vocab."
            )
        source_tokens = list(target_vocab)
    if any(not isinstance(token, str) for token in source_tokens):
        raise ValueError("Checkpoint vocabulary metadata contains non-string tokens.")
    source_vocab = {token: index for index, token in enumerate(source_tokens)}
    if len(source_vocab) != len(source_tokens):
        raise ValueError("Checkpoint vocabulary metadata contains duplicate tokens.")
    target_languages = list(target_languages or [])
    source_languages = list(source_languages or [])
    if set(source_vocab) - set(target_vocab):
        raise ValueError("Target vocabulary removed tokens used by the source checkpoint.")
    if set(source_languages) - set(target_languages):
        raise ValueError("Target languages removed IDs used by the source checkpoint.")

    current = model.state_dict()
    compatible: dict[str, torch.Tensor] = {}
    remapped: list[str] = []
    text_key = "dit.text_embed.text_embed.weight"
    language_keys = {"dit.lang_embed.weight", "dit.text_embed.lang_embed.weight"}
    for key, value in source_model.items():
        if key not in current:
            continue
        if key == text_key and source_vocab != dict(target_vocab):
            compatible[key] = _remap_text_embedding(value, current[key], source_vocab, target_vocab)
            remapped.append(key)
        elif key in language_keys and source_languages and target_languages and source_languages != target_languages:
            compatible[key] = _remap_language_embedding(value, current[key], source_languages, target_languages)
            remapped.append(key)
        elif current[key].shape == value.shape:
            compatible[key] = value
        else:
            raise ValueError(
                f"Checkpoint tensor {key!r} has shape {tuple(value.shape)}, but the "
                f"current model expects {tuple(current[key].shape)}. Only vocabulary and "
                "language extensions can be remapped between stages."
            )
    if text_key not in compatible:
        raise ValueError("Checkpoint does not contain the X-Voice text embedding.")
    model.load_state_dict(compatible, strict=False)
    return tuple(remapped)
