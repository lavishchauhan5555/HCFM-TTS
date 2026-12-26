from __future__ import annotations

import math
import json
import random
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from ..data.dataset import ManifestDataset, collate_cached_features
from ..data.text import (
    XVoiceTextTokenizer,
    encode_text_batch,
    validate_checkpoint_text_vocab,
)
from ..models.hcfm_dit import HCFMDiT
from ..models.pretrained import load_hcfm_checkpoint_weights, load_xvoice_dit_weights
from .lora import add_dit_lora
from .._training_utils import set_parameters_trainable
from .batching import FrameBudgetBatchSampler
from .calibration import LatentCalibration, metric_at_time
from .distributed import all_reduce_mean, distributed_mean_loss
from .flow import make_tier_path, sample_logit_normal, semantic_loss_weight


def _seed_everything(seed: int, rank: int = 0) -> None:
    seed += rank
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _unfrozen_block_indices(train_cfg: dict, block_count: int) -> tuple[int, ...]:
    """Return explicitly trainable boundary blocks for a frozen backbone."""
    first = int(train_cfg.get("unfreeze_first_n_blocks", 0))
    last = int(train_cfg.get("unfreeze_last_n_blocks", 0))
    if first < 0 or last < 0:
        raise ValueError("unfreeze_first_n_blocks and unfreeze_last_n_blocks must be non-negative.")
    if bool(train_cfg.get("unfreeze_first_last_blocks", False)) and first == 0 and last == 0:
        first = last = 1
    if first + last > block_count:
        raise ValueError(
            f"Requested {first} first and {last} last trainable blocks, "
            f"but the backbone has only {block_count}."
        )
    indices = set(range(first))
    if last:
        indices.update(range(block_count - last, block_count))
    return tuple(sorted(indices))


def _optimizer_groups(model: torch.nn.Module, weight_decay: float):
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (decay if parameter.ndim >= 2 and not name.endswith("bias") else no_decay).append(parameter)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def _lr_multiplier(step: int, warmup_steps: int, total_steps: int) -> float:
    if warmup_steps and step < warmup_steps:
        return max(1e-8, (step + 1) / warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


def _next_batch(loader, iterator, sampler=None, sampler_epoch: int = 0):
    try:
        return next(iterator), iterator, sampler_epoch
    except StopIteration:
        sampler_epoch += 1
        if sampler is not None:
            sampler.set_epoch(sampler_epoch)
        iterator = iter(loader)
        return next(iterator), iterator, sampler_epoch


def _capture_rng_state(device: torch.device) -> dict:
    return {
        "python_rng_state": random.getstate(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def _restore_rng_state(state: dict, device: torch.device) -> None:
    random.setstate(state["python_rng_state"])
    torch.set_rng_state(state["torch_rng_state"].cpu())
    cuda_rng_state = state.get("cuda_rng_state")
    if device.type == "cuda" and cuda_rng_state is not None:
        if isinstance(cuda_rng_state, (list, tuple)):
            cuda_rng_state = cuda_rng_state[device.index or 0]
        torch.cuda.set_rng_state(cuda_rng_state.cpu(), device)


def _collect_rng_states(device: torch.device, world_size: int) -> list[dict]:
    local_state = _capture_rng_state(device)
    if world_size == 1:
        return [local_state]
    gathered_states: list[dict | None] = [None] * world_size
    dist.all_gather_object(gathered_states, local_state)
    return [state for state in gathered_states if state is not None]


def _checkpoint_state(model, optimizer, scheduler, scaler, step, config, calibration,
                      pretrained_source, pretrained_parameter_keys, freeze_pretrained,
                      rng_states, world_size, sampler_epoch, sampler_batches_in_epoch):
    return {
        "model": model.module.state_dict() if isinstance(model, DistributedDataParallel) else model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "step": step,
        "config": config,
        "pretrained_backbone": pretrained_source,
        "pretrained_parameter_keys": list(pretrained_parameter_keys),
        "freeze_pretrained": freeze_pretrained,
        "distributed_world_size": world_size,
        "rank_rng_states": rng_states,
        "sampler_epoch": sampler_epoch,
        "sampler_batches_in_epoch": sampler_batches_in_epoch,
        "calibration": {key: getattr(calibration, key).detach().cpu() for key in
                        ("mean", "whitening", "dewhitening", "jacobian_weight", "covariance")},
    }


def train(config: dict, manifest: str, cache_dir: str, calibration_path: str,
          output: str, steps: int, device: str = "cuda", resume: str | None = None,
          init_from: str | None = None, rank: int = 0, world_size: int = 1,
          local_rank: int = 0) -> None:
    """Train HCFM with X-Voice DiT initialization and the joint HD-CFM objective."""
    _seed_everything(int(config.get("seed", 1337)), rank)
    device = torch.device(device)
    if world_size > 1:
        if not dist.is_initialized() or dist.get_world_size() != world_size:
            raise RuntimeError(
                "Multi-process training must be launched through the distributed CLI "
                "so every rank joins the same process group."
            )
        if dist.get_rank() != rank:
            raise RuntimeError(f"Training rank {rank} does not match process-group rank {dist.get_rank()}.")
    model_cfg, flow_cfg, train_cfg = config["model"], config["flow"], config["train"]
    freeze_pretrained = bool(train_cfg.get("freeze_pretrained", False))
    if resume and init_from:
        raise ValueError("Use either resume or init_from, not both.")

    custom_vocab = model_cfg.get("vocab_path") is not None
    text_tokenizer = XVoiceTextTokenizer.from_config(model_cfg)
    target_languages = list(model_cfg.get("languages") or [])
    if len(set(target_languages)) != len(target_languages):
        raise ValueError("model.languages must contain unique language codes in stable ID order.")
    model_cfg["languages"] = target_languages or None
    source_tokenizer = None
    if custom_vocab:
        source_tokenizer = XVoiceTextTokenizer.from_huggingface(
            model_cfg["xvoice_hf_repo"],
            model_cfg.get("xvoice_hf_vocab_file", "XVoice_Base_Stage1/vocab.txt"),
            revision=model_cfg.get("xvoice_hf_revision", "main"),
        )
    remap_text_embedding = (
        source_tokenizer is not None
        and source_tokenizer.token_to_id != text_tokenizer.token_to_id
    )
    model_cfg["text_vocab"] = text_tokenizer.vocab_size
    model_cfg["xvoice_hf_vocab_sha256"] = text_tokenizer.vocab_sha256
    model_cfg["xvoice_hf_vocab_tokens"] = list(text_tokenizer.token_to_id)
    source_languages = list(model_cfg.get("xvoice_hf_languages") or [])
    if target_languages and not source_languages:
        raise ValueError(
            "Set model.xvoice_hf_languages to the language order used by the configured "
            "X-Voice checkpoint before extending model.languages."
        )
    if len(set(source_languages)) != len(source_languages):
        raise ValueError("model.xvoice_hf_languages must contain unique language codes.")
    if rank == 0:
        vocab_source = model_cfg["vocab_path"] if custom_vocab else (
            f"{model_cfg.get('xvoice_hf_repo')}:"
            f"{model_cfg.get('xvoice_hf_vocab_file', 'XVoice_Base_Stage1/vocab.txt')}"
        )
        print(f"Loaded text vocabulary: {text_tokenizer.vocab_size} tokens from {vocab_source}.")

    model = HCFMDiT(
        latent_dim=int(config["codec"].get("latent_dim", 512)),
        dim=model_cfg["dim"], depth=model_cfg["depth"], heads=model_cfg["heads"],
        ff_mult=model_cfg["ff_mult"], text_vocab=model_cfg["text_vocab"],
        semantic_vocab=model_cfg["semantic_vocab"], dropout=model_cfg["dropout"],
        languages=model_cfg.get("languages"),
    ).to(device)

    lora_enabled = bool(train_cfg.get("lora_enabled", False))
    lora_layer_count = 0
    if lora_enabled:
        lora_layer_count = add_dit_lora(
            model.dit,
            rank=int(train_cfg.get("lora_rank", 8)),
            alpha=float(train_cfg.get("lora_alpha", 16.0)),
        )
        if rank == 0:
            print(
                f"Enabled DiT LoRA on {lora_layer_count} Linear layers "
                f"(rank={train_cfg.get('lora_rank', 8)}, alpha={train_cfg.get('lora_alpha', 16.0)})."
            )

    calibration_state = torch.load(calibration_path, map_location=device, weights_only=False)
    calibration = LatentCalibration(**calibration_state)
    dataset = ManifestDataset(manifest, cache_dir)
    if not len(dataset):
        raise ValueError("Training manifest is empty.")
    worker_count = int(train_cfg.get("num_workers", 0))
    loader_options = {
        "num_workers": worker_count,
        "collate_fn": collate_cached_features,
        "pin_memory": device.type == "cuda",
    }
    if worker_count > 0:
        loader_options["persistent_workers"] = bool(
            train_cfg.get("persistent_workers", True)
        )
        loader_options["prefetch_factor"] = max(
            1, int(train_cfg.get("prefetch_factor", 2))
        )
    frame_budget = int(train_cfg.get("batch_size_frames", 0))
    if frame_budget:
        cache_path = Path(cache_dir) if cache_dir is not None else None
        lengths_path = cache_path / "sequence_lengths.json" if cache_path is not None else None
        if lengths_path is None or not lengths_path.is_file():
            raise FileNotFoundError(
                "Frame-budget batching needs cache/sequence_lengths.json. "
                "Run hcfm-prepare with this version before training."
            )
        sequence_lengths = json.loads(lengths_path.read_text(encoding="utf-8"))
        if len(sequence_lengths) != len(dataset):
            raise ValueError(
                f"Cache length index has {len(sequence_lengths)} entries for {len(dataset)} manifest rows."
            )
        sampler = FrameBudgetBatchSampler(
            sequence_lengths,
            frame_budget,
            int(train_cfg.get("max_samples", 32)),
            num_replicas=world_size,
            rank=rank,
            seed=int(config.get("seed", 1337)),
        )
        loader = DataLoader(
            dataset,
            batch_sampler=sampler,
            **loader_options,
        )
        if rank == 0:
            print(
                f"Frame-budget batching: {frame_budget} Mimi frames/GPU, "
                f"max {train_cfg.get('max_samples', 32)} samples/GPU."
            )
    else:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=int(config.get("seed", 1337)),
            drop_last=False,
        )
        loader = DataLoader(
            dataset,
            batch_size=int(train_cfg.get("batch_size", 1)),
            shuffle=False,
            sampler=sampler,
            drop_last=False,
            **loader_options,
        )
    sampler_epoch = 0
    if sampler is not None:
        sampler.set_epoch(sampler_epoch)
    sampler_batches_in_epoch = 0

    start_step = 0
    pretrained_source = None
    pretrained_parameter_keys: tuple[str, ...] = ()
    resume_state = None
    rng_state_to_restore = None
    if resume:
        state = torch.load(resume, map_location=device, weights_only=False)
        validate_checkpoint_text_vocab(state, text_tokenizer, target_languages)
        if bool(state.get("freeze_pretrained", False)) != freeze_pretrained:
            raise ValueError(
                "The freeze_pretrained setting differs from the resume checkpoint. "
                "Use init_from to start a new fine-tuning stage with a fresh optimizer."
            )
        old_train_cfg = state.get("config", {}).get("train", {})
        if bool(old_train_cfg.get("lora_enabled", False)) != lora_enabled:
            raise ValueError("The LoRA setting differs from the resume checkpoint. Use --init-from for a new run.")
        for option, default in (("batch_size_frames", 0), ("max_samples", 32)):
            if int(old_train_cfg.get(option, default)) != int(train_cfg.get(option, default)):
                raise ValueError(
                    f"{option} differs from the resume checkpoint. Use --init-from for a new run."
                )
        for option, default in (("lora_rank", 8), ("lora_alpha", 16.0)):
            if old_train_cfg.get(option, default) != train_cfg.get(option, default):
                raise ValueError(f"{option} differs from the resume checkpoint. Use --init-from for a new run.")
        checkpoint_config = state.get("config")
        checkpoint_train_cfg = (
            checkpoint_config.get("train", {})
            if isinstance(checkpoint_config, dict) else {}
        )
        changed_freeze_options = [
            option for option in (
                "unfreeze_first_last_blocks",
                "unfreeze_text_embedding",
            )
            if bool(checkpoint_train_cfg.get(option, False))
            != bool(train_cfg.get(option, False))
        ]
        changed_freeze_options.extend(
            option for option in ("unfreeze_first_n_blocks", "unfreeze_last_n_blocks")
            if int(checkpoint_train_cfg.get(option, 0)) != int(train_cfg.get(option, 0))
        )
        if changed_freeze_options:
            raise ValueError(
                f"Resume freeze options differ from the checkpoint: {changed_freeze_options}. "
                "Use init_from to start with a fresh optimizer."
            )
        model.load_state_dict(state["model"])
        start_step = int(state["step"])
        pretrained_source = state.get("pretrained_backbone")
        pretrained_parameter_keys = tuple(state.get("pretrained_parameter_keys", ()))
        resume_state = state
    elif init_from:
        state = torch.load(init_from, map_location=device, weights_only=False)
        if "model" not in state:
            raise ValueError("init_from must point to an HCFM training checkpoint.")
        remapped_keys = load_hcfm_checkpoint_weights(
            model, state, text_tokenizer.token_to_id, target_languages,
            target_vocab_sha256=text_tokenizer.vocab_sha256,
        )
        pretrained_source = state.get("pretrained_backbone")
        remapped_dit_keys = {key.removeprefix("dit.") for key in remapped_keys}
        pretrained_parameter_keys = tuple(
            key for key in state.get("pretrained_parameter_keys", ())
            if key not in remapped_dit_keys
        )
    else:
        report = load_xvoice_dit_weights(
            model.dit,
            model_cfg["xvoice_hf_repo"],
            model_cfg["xvoice_hf_file"],
            revision=model_cfg.get("xvoice_hf_revision", "main"),
            vocab_mapping=(
                (source_tokenizer.token_to_id, text_tokenizer.token_to_id)
                if remap_text_embedding and source_tokenizer is not None else None
            ),
            partially_loaded_keys=(
                ("text_embed.text_embed.weight",) if remap_text_embedding else ()
            ),
            language_mapping=(source_languages, target_languages)
            if source_languages and target_languages and source_languages != target_languages
            else None,
        )
        if report.loaded == 0:
            raise RuntimeError("No X-Voice DiT tensors matched. Check checkpoint revision and backbone configuration.")
        if remap_text_embedding and "text_embed.text_embed.weight" not in report.remapped_parameter_keys:
            raise RuntimeError(
                "The X-Voice text embedding could not be remapped to the custom vocabulary."
            )
        if not remap_text_embedding and "text_embed.text_embed.weight" not in report.loaded_parameter_keys:
            raise RuntimeError(
                "The X-Voice text embedding did not load. Check that the selected vocab file "
                "and DiT checkpoint come from the same X-Voice revision."
            )
        pretrained_source = report.source
        pretrained_parameter_keys = report.loaded_parameter_keys
        if rank == 0:
            if remap_text_embedding and source_tokenizer is not None:
                shared_tokens = (
                    source_tokenizer.token_to_id.keys()
                    & text_tokenizer.token_to_id.keys()
                )
                new_tokens = len(text_tokenizer.token_to_id) - len(shared_tokens)
                embedding_note = (
                    f" Reused pretrained embeddings for {len(shared_tokens)} shared tokens; "
                    f"{new_tokens} new token rows are randomly initialized. The remapped "
                    "text embedding remains trainable."
                )
            else:
                embedding_note = " The pretrained text embedding was loaded."
            print(
                f"Loaded {report.loaded} X-Voice DiT tensors; skipped {report.skipped} "
                f"tensors from {report.source}.{embedding_note}"
            )

    frozen_count = 0
    unfreeze_blocks = _unfrozen_block_indices(
        train_cfg, len(model.dit.transformer_blocks)
    )
    if freeze_pretrained:
        trainable_prefixes = [f"transformer_blocks.{index}." for index in unfreeze_blocks]
        if bool(train_cfg.get("unfreeze_text_embedding", False)):
            trainable_prefixes.append("text_embed.text_embed.weight")
        frozen_count = set_parameters_trainable(
            model.dit,
            pretrained_parameter_keys,
            trainable=False,
            trainable_prefixes=trainable_prefixes,
        )
        if rank == 0:
            trainable_count = len(pretrained_parameter_keys) - frozen_count
            print(
                f"Froze {frozen_count} transferred X-Voice parameters and left "
                f"{trainable_count} transferred parameters trainable by configuration; "
                "new adapters and HCFM heads remain trainable."
            )

    if start_step >= steps:
        raise ValueError(f"Resume checkpoint is already at step {start_step}; requested total steps is {steps}.")

    optimizer = torch.optim.AdamW(
        _optimizer_groups(model, float(train_cfg.get("weight_decay", 0.01))),
        lr=float(train_cfg["learning_rate"]),
        betas=tuple(train_cfg.get("betas", [0.9, 0.999])),
        eps=float(train_cfg.get("adam_epsilon", 1e-8)),
    )
    warmup_steps = int(train_cfg.get("warmup_steps", 2000))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: _lr_multiplier(step, warmup_steps, steps)
    )

    precision = str(train_cfg.get("mixed_precision", "bf16")).lower()
    amp_enabled = device.type == "cuda" and precision in {"bf16", "fp16"}
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled and amp_dtype == torch.float16)

    if resume_state is not None:
        optimizer.load_state_dict(resume_state["optimizer"])
        scheduler.load_state_dict(resume_state["scheduler"])
        if resume_state.get("scaler") and scaler.is_enabled():
            scaler.load_state_dict(resume_state["scaler"])
        if "rank_rng_states" in resume_state or "python_rng_state" in resume_state:
            rank_rng_states = resume_state.get("rank_rng_states")
            checkpoint_world_size = int(resume_state.get("distributed_world_size", 1))
            if rank_rng_states is not None:
                if checkpoint_world_size != world_size:
                    raise ValueError(
                        "Cannot resume with a different distributed world size. "
                        "Use --init-from to start a new run with a different GPU count."
                    )
                if len(rank_rng_states) != world_size:
                    raise ValueError("Checkpoint does not contain RNG state for every distributed rank.")
                rng_state_to_restore = rank_rng_states[rank]
            else:
                rng_state_to_restore = resume_state

        sampler_epoch = int(resume_state.get("sampler_epoch", 0))
        sampler_batches_in_epoch = int(resume_state.get("sampler_batches_in_epoch", 0))
        if sampler is not None:
            sampler.set_epoch(sampler_epoch)

    loader_iterator = iter(loader)
    for _ in range(sampler_batches_in_epoch):
        try:
            next(loader_iterator)
        except StopIteration as exc:
            raise ValueError("Checkpoint sampler position exceeds the current epoch length.") from exc
    if rng_state_to_restore is not None:
        _restore_rng_state(rng_state_to_restore, device)

    accumulation = max(1, int(train_cfg.get("gradient_accumulation_steps", 1)))
    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()
    model.train()
    if world_size > 1:
        ddp_kwargs = {"find_unused_parameters": True}
        if device.type == "cuda":
            ddp_kwargs.update(device_ids=[local_rank], output_device=local_rank)
        model = DistributedDataParallel(model, **ddp_kwargs)
    base_model = model.module if isinstance(model, DistributedDataParallel) else model
    if freeze_pretrained:
        base_model.dit.transformer_blocks.eval()
        for block_index in unfreeze_blocks:
            base_model.dit.transformer_blocks[block_index].train()
    optimizer.zero_grad(set_to_none=True)
    log_flow = log_semantic = 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for step in range(start_step + 1, steps + 1):
        step_started = time.perf_counter()
        step_frames = 0
        for micro_step in range(accumulation):
            previous_sampler_epoch = sampler_epoch
            cpu_batch, loader_iterator, sampler_epoch = _next_batch(
                loader, loader_iterator, sampler, sampler_epoch
            )
            if sampler_epoch != previous_sampler_epoch:
                sampler_batches_in_epoch = 0
            sampler_batches_in_epoch += 1
            semantic = cpu_batch["semantic"].to(device, non_blocking=True)
            valid_mask = cpu_batch["valid"].to(device, non_blocking=True)
            tiers = tuple(tier.to(device, non_blocking=True) for tier in cpu_batch["tiers"])
            batch_size, sequence_length = semantic.shape
            lengths = valid_mask.sum(dim=1).tolist()
            step_frames += sum(int(length) for length in lengths)

            ref_lengths = []
            for length in lengths:
                if length < 2:
                    ref_lengths.append(0)
                else:
                    ref_lengths.append(random.randint(max(1, length // 10), max(1, length // 3)))
            positions = torch.arange(sequence_length, device=device)[None, :]
            ref_lengths_tensor = torch.tensor(ref_lengths, device=device)[:, None]
            target_mask = valid_mask & (positions >= ref_lengths_tensor)

            # Mimi codebook 0 is the discrete semantic stream; codebooks 1-7 are acoustic.
            # Split an affine ZCA transform by applying the same shared mean offset to
            # each tier; tier2 + tier3 is then exactly calibration.whiten(combined).
            whitened_mean = calibration.mean @ calibration.whitening
            tier2_whitened = tiers[1] @ calibration.whitening - 0.5 * whitened_mean
            tier3_whitened = tiers[2] @ calibration.whitening - 0.5 * whitened_mean
            acoustic_tiers = (tier2_whitened, tier3_whitened)
            time = sample_logit_normal(batch_size, device)
            noisy, target_velocity = make_tier_path(
                acoustic_tiers, time, flow_cfg["tier_onsets"][1:], flow_cfg["tier_windows"][1:]
            )

            prompt = torch.zeros_like(noisy)
            clean_acoustic = acoustic_tiers[0] + acoustic_tiers[1]
            for batch_index, ref_length in enumerate(ref_lengths):
                if ref_length:
                    reference = clean_acoustic[batch_index, :ref_length]
                    jitter = torch.randn_like(reference) * float(flow_cfg["prompt_noise_std"])
                    prompt[batch_index, :ref_length] = reference + jitter
            # Reference frames are provided only through the explicit prompt channel.
            noisy = noisy.masked_fill((valid_mask & (positions < ref_lengths_tensor))[..., None], 0.0)

            kappa = 0.5 * (1.0 - torch.cos(torch.pi * time))
            masked = (torch.rand_like(semantic.float()) < (1.0 - kappa[:, None])) & target_mask
            semantic_input = semantic.masked_fill(masked, model_cfg["semantic_vocab"])
            texts = encode_text_batch(
                cpu_batch["texts"], device, text_tokenizer, cpu_batch["languages"],
                ipa_backend=train_cfg.get("ipa_backend", "grapheme"),
            )

            drop = random.random()
            drop_text = drop < 0.1
            drop_audio = drop < 0.2  # first 10% drop both; next 10% drop prompt audio only
            if drop_audio:
                for batch_index, ref_length in enumerate(ref_lengths):
                    semantic_input[batch_index, :ref_length] = model_cfg["semantic_vocab"]

            try:
                language_ids = torch.tensor(
                    [base_model.dit.lang_to_id[language] for language in cpu_batch["languages"]],
                    dtype=torch.long, device=device,
                )
            except KeyError as exc:
                raise ValueError(f"Unsupported X-Voice language code {exc.args[0]!r}.") from exc

            sync_context = (
                model.no_sync()
                if isinstance(model, DistributedDataParallel) and micro_step < accumulation - 1
                else nullcontext()
            )
            with sync_context:
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    logits, velocity = model(
                        noisy, prompt, texts, time, semantic_tokens=semantic_input,
                        language_ids=language_ids, mask=valid_mask,
                        drop_audio_cond=drop_audio, drop_text=drop_text, drop_lang=drop_text,
                    )

                metric = metric_at_time(calibration.jacobian_weight, time)
                flow_error = (velocity.float() - target_velocity.float()).square()
                flow_error = flow_error * metric[:, None, :]
                flow_error = flow_error * target_mask[..., None]
                flow_loss = distributed_mean_loss(
                    flow_error.sum(),
                    target_mask.sum() * flow_error.shape[-1],
                )

                # PDF objective: gamma(t)=kappa_dot(t)/(1-kappa(t)) weights masked semantic CE.
                ce = F.cross_entropy(logits.float().transpose(1, 2), semantic, reduction="none")
                semantic_weight = semantic_loss_weight(time)
                semantic_loss = distributed_mean_loss(
                    (ce * masked * semantic_weight[:, None]).sum(),
                    masked.sum(),
                )
                loss = (flow_loss + semantic_loss) / accumulation

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
            log_flow += float(flow_loss.detach()) / accumulation
            log_semantic += float(semantic_loss.detach()) / accumulation

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg.get("grad_clip", 1.0)))
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        if step % int(train_cfg.get("log_every", 50)) == 0:
            logged = all_reduce_mean(
                torch.tensor([log_flow, log_semantic], device=device, dtype=torch.float64)
            )
            if rank == 0:
                total = float(logged.sum())
                step_seconds = time.perf_counter() - step_started
                peak_memory = (
                    torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    if device.type == "cuda" else 0.0
                )
                print(f"step={step} loss={total:.4f} flow={logged[0]:.4f} semantic={logged[1]:.4f} "
                      f"lr={scheduler.get_last_lr()[0]:.3e} step_s={step_seconds:.2f} "
                      f"mimi_frames_per_s={step_frames / max(step_seconds, 1e-6):.1f} "
                      f"peak_gpu_gib={peak_memory:.1f}")
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            log_flow = log_semantic = 0.0
        if step % int(train_cfg.get("save_every", 1000)) == 0 or step == steps:
            rng_states = _collect_rng_states(device, world_size)
            if rank == 0:
                state = _checkpoint_state(
                    model, optimizer, scheduler, scaler, step, config, calibration,
                    pretrained_source, pretrained_parameter_keys, freeze_pretrained,
                    rng_states, world_size, sampler_epoch, sampler_batches_in_epoch,
                )
                torch.save(state, output_path / f"step_{step}.pt")
                torch.save(state, output_path / "latest.pt")
            if world_size > 1:
                dist.barrier()
