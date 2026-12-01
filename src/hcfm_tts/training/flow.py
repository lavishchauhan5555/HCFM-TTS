from __future__ import annotations

import math

import torch


def tier_schedule(time: torch.Tensor, onsets: list[float], windows: list[float]) -> tuple[torch.Tensor, torch.Tensor]:
    alphas, derivatives = [], []
    for onset, window in zip(onsets, windows):
        if window < 0.4:
            raise ValueError("Tier windows must be at least 0.4 to bound schedule slope.")
        phase = ((time - onset) / window).clamp(0, 1)
        active = ((time >= onset) & (time <= onset + window)).to(time.dtype)
        alpha = torch.where(time < onset, 0.0, torch.where(time > onset + window, 1.0, 0.5 * (1 - torch.cos(math.pi * phase))))
        derivative = active * (math.pi / (2 * window)) * torch.sin(math.pi * phase)
        alphas.append(alpha)
        derivatives.append(derivative)
    return torch.stack(alphas, -1), torch.stack(derivatives, -1)


def make_tier_path(tiers: tuple[torch.Tensor, ...], time: torch.Tensor, onsets: list[float], windows: list[float]):
    alpha, derivative = tier_schedule(time, onsets, windows)
    count = len(tiers)
    noises = [torch.randn_like(tier) / math.sqrt(count) for tier in tiers]
    state, velocity = torch.zeros_like(tiers[0]), torch.zeros_like(tiers[0])
    for index, (tier, noise) in enumerate(zip(tiers, noises)):
        a = alpha[:, index, None, None]
        da = derivative[:, index, None, None]
        state = state + a * tier + (1 - a) * noise
        velocity = velocity + da * (tier - noise)
    return state, velocity


def sample_logit_normal(batch: int, device: torch.device) -> torch.Tensor:
    return torch.randn(batch, device=device).sigmoid()


def cosine_unmask_probability(time: torch.Tensor) -> torch.Tensor:
    """Semantic reveal schedule κ(t), from fully masked to fully revealed."""
    return 0.5 * (1 - torch.cos(math.pi * time))


def semantic_loss_weight(time: torch.Tensor, denominator_floor: float = 1e-5) -> torch.Tensor:
    """γ(t)=κ̇(t)/(1-κ(t)) for the absorbing-state semantic CTMC objective."""
    kappa = cosine_unmask_probability(time)
    kappa_dot = 0.5 * math.pi * torch.sin(math.pi * time)
    return kappa_dot / (1.0 - kappa).clamp_min(denominator_floor)


def weighted_flow_loss(prediction, target, metric, mask=None):
    error = (prediction - target).square() * metric[:, None, :]
    if mask is not None:
        error = error * mask[..., None]
        return error.sum() / (mask.sum().clamp_min(1) * error.shape[-1])
    return error.mean()
