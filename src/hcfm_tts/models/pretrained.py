from __future__ import annotations

from dataclasses import dataclass

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn


@dataclass
class BackboneLoadReport:
    loaded: int
    skipped: int
    source: str
    loaded_parameter_keys: tuple[str, ...] = ()


def load_xvoice_dit_weights(model: nn.Module, repo: str, filename: str, revision: str = "main") -> BackboneLoadReport:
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
    for original_key, value in state.items():
        key = original_key
        changed = True
        while changed:
            changed = False
            for prefix in ("module.", "model.", "ema_model."):
                if key.startswith(prefix):
                    key = key[len(prefix):]
                    changed = True
        if key in target and target[key].shape == value.shape:
            compatible[key] = value
            if key in parameter_keys:
                loaded_parameter_keys.append(key)

    model.load_state_dict(compatible, strict=False)
    return BackboneLoadReport(
        len(compatible),
        len(state) - len(compatible),
        path,
        tuple(loaded_parameter_keys),
    )
