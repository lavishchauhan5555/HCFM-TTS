from __future__ import annotations

from collections.abc import Iterable

from torch import nn


def set_parameters_trainable(
    module: nn.Module,
    parameter_names: Iterable[str],
    trainable: bool,
) -> int:
    parameters = dict(module.named_parameters())
    names = tuple(parameter_names)
    if not names:
        raise ValueError("No pretrained parameter names were provided.")

    missing = set(names) - parameters.keys()
    if missing:
        name = sorted(missing)[0]
        raise ValueError(f"Pretrained parameter {name!r} is not present in the model.")

    for name in names:
        parameters[name].requires_grad_(trainable)
    return len(names)
