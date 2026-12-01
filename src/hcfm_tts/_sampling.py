from __future__ import annotations

import torch


def finalize_semantic_tokens(
    semantic: torch.Tensor,
    logits: torch.Tensor,
    ref_len: int,
    mask_id: int,
) -> torch.Tensor:
    generated = semantic[:, ref_len:]
    remaining = generated.eq(mask_id)
    if remaining.any():
        predicted = logits[:, ref_len:].argmax(-1)
        semantic[:, ref_len:] = torch.where(remaining, predicted, generated)
    return semantic
