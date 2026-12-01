from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class LatentCalibration:
    mean: torch.Tensor
    whitening: torch.Tensor
    dewhitening: torch.Tensor
    jacobian_weight: torch.Tensor
    covariance: torch.Tensor | None = None

    def to(self, device: torch.device | str) -> "LatentCalibration":
        covariance = self.covariance.to(device) if self.covariance is not None else None
        mean = self.mean.to(device)
        whitening = self.whitening.to(device)
        dewhitening = self.dewhitening.to(device)
        jacobian_weight = self.jacobian_weight.to(device)
        return LatentCalibration(mean, whitening, dewhitening, jacobian_weight, covariance)

    def whiten(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) @ self.whitening

    def unwhiten(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.dewhitening + self.mean


class ZCAAccumulator:
    """Numerically stable streaming mean/covariance for a large calibration corpus."""

    def __init__(self, device: torch.device | str, dimension: int):
        self.device = torch.device(device)
        self.dimension = dimension
        self.count = 0
        self.mean = torch.zeros(dimension, dtype=torch.float64, device=self.device)
        self.scatter = torch.zeros((dimension, dimension), dtype=torch.float64, device=self.device)

    @torch.no_grad()
    def update(self, samples: torch.Tensor) -> None:
        x = samples.reshape(-1, samples.shape[-1]).to(device=self.device, dtype=torch.float64)
        if x.shape[0] == 0:
            return
        batch_count = x.shape[0]
        batch_mean = x.mean(0)
        centered = x - batch_mean
        batch_scatter = centered.T @ centered
        if self.count == 0:
            self.mean.copy_(batch_mean)
            self.scatter.copy_(batch_scatter)
            self.count = batch_count
            return
        combined_count = self.count + batch_count
        delta = batch_mean - self.mean
        correction = torch.outer(delta, delta) * (self.count * batch_count / combined_count)
        self.scatter.add_(batch_scatter + correction)
        self.mean.add_(delta * (batch_count / combined_count))
        self.count = combined_count

    @torch.no_grad()
    def finish(self, epsilon: float = 1e-5) -> "LatentCalibration":
        if self.count < 2:
            raise ValueError("At least two latent frames are required to fit ZCA.")
        mean = self.mean.float()
        covariance = self.scatter / (self.count - 1)
        covariance += epsilon * torch.eye(self.dimension, dtype=covariance.dtype, device=self.device)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        eigenvalues = eigenvalues.clamp_min(torch.finfo(eigenvalues.dtype).eps).float()
        eigenvectors = eigenvectors.float()
        whitening = (eigenvectors * eigenvalues.rsqrt().unsqueeze(0)) @ eigenvectors.T
        dewhitening = (eigenvectors * eigenvalues.sqrt().unsqueeze(0)) @ eigenvectors.T
        return LatentCalibration(
            mean,
            whitening,
            dewhitening,
            torch.ones_like(mean),
            covariance.float(),
        )


def fit_zca(samples: torch.Tensor, epsilon: float = 1e-5) -> LatentCalibration:
    """Fit regularized full-channel ZCA from [N,D] or [B,L,D] samples."""
    accumulator = ZCAAccumulator(samples.device, samples.shape[-1])
    accumulator.update(samples)
    return accumulator.finish(epsilon)


def estimate_decoder_sensitivity(decoder, calibration: LatentCalibration, acoustic: torch.Tensor,
                                 semantic: torch.Tensor, probes: int = 16, batch_size: int = 4) -> torch.Tensor:
    """Hutchinson estimate of diag(J'J) in whitened acoustic coordinates."""
    sensitivity_sum = torch.zeros_like(calibration.mean, dtype=torch.float64)
    sample_count = 0
    for start in range(0, acoustic.shape[0], batch_size):
        acoustic_batch = acoustic[start:start + batch_size].detach().float()
        semantic_batch = semantic[start:start + batch_size].detach().float()
        x0 = calibration.whiten(acoustic_batch)
        for _ in range(probes):
            x = x0.detach().requires_grad_(True)
            waveform = decoder.decode_latent(semantic_batch + calibration.unwhiten(x))
            probe = torch.empty_like(waveform).bernoulli_(0.5).mul_(2).sub_(1)
            grad = torch.autograd.grad((waveform * probe).sum(), x, retain_graph=False)[0]
            sensitivity_sum += grad.double().square().sum(dim=(0, 1))
            sample_count += grad.shape[0] * grad.shape[1]
    sensitivity = (sensitivity_sum / max(1, sample_count)).float()
    return (sensitivity / sensitivity.mean().clamp_min(1e-8)).clamp_min(1e-4)


def metric_at_time(weight: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
    """The monograph's W(t)=(1-t²)W₀+t²I time-annealed metric."""
    beta = time.square()
    return (1.0 - beta[..., None]) * weight + beta[..., None]
