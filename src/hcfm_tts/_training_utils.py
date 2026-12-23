from __future__ import annotations

from collections.abc import Iterable

from torch import nn


def set_parameters_trainable(
    module: nn.Module,
    parameter_names: Iterable[str],
    trainable: bool,
    trainable_prefixes: Iterable[str] = (),
) -> int:
    parameters = dict(module.named_parameters())
    names = tuple(parameter_names)
    prefixes = tuple(trainable_prefixes)
    if not names:
        raise ValueError("No pretrained parameter names were provided.")

    missing = set(names) - parameters.keys()
    if missing:
        name = sorted(missing)[0]
        raise ValueError(f"Pretrained parameter {name!r} is not present in the model.")

    changed = 0
    for name in names:
        keep_trainable = not trainable and any(name.startswith(prefix) for prefix in prefixes)
        parameters[name].requires_grad_(True if keep_trainable else trainable)
        if not keep_trainable:
            changed += 1
    return changed
