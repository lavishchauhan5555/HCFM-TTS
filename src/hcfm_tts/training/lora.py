from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def add_dit_lora(model: nn.Module, rank: int = 8, alpha: float = 16.0) -> int:
    """Add trainable LoRA branches to every Linear layer in the DiT blocks.

    The base Linear parameters and state-dict names stay intact, which lets the
    existing X-Voice loader initialize the backbone without special conversion.
    """
    if rank <= 0:
        raise ValueError("LoRA rank must be a positive integer.")
    if alpha <= 0:
        raise ValueError("LoRA alpha must be positive.")

    count = 0
    scale = alpha / rank
    for module in model.transformer_blocks.modules():
        if not isinstance(module, nn.Linear):
            continue
        if hasattr(module, "lora_A"):
            continue
        module.register_parameter(
            "lora_A", nn.Parameter(torch.empty(rank, module.in_features, device=module.weight.device,
                                                dtype=module.weight.dtype))
        )
        module.register_parameter(
            "lora_B", nn.Parameter(torch.zeros(module.out_features, rank, device=module.weight.device,
                                                dtype=module.weight.dtype))
        )
        nn.init.kaiming_uniform_(module.lora_A, a=5 ** 0.5)

        def apply_lora(linear, inputs, output, multiplier=scale):
            x = inputs[0]
            return output + F.linear(F.linear(x, linear.lora_A), linear.lora_B) * multiplier

        module.register_forward_hook(apply_lora)
        count += 1
    if count == 0:
        raise ValueError("No Linear layers found in the DiT transformer blocks for LoRA.")
    return count
