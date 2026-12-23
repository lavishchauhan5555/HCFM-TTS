from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class DistributedContext:
    device: torch.device
    rank: int
    world_size: int
    local_rank: int

    @property
    def enabled(self) -> bool:
        return self.world_size > 1

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0


def initialize_distributed(requested_device: str) -> DistributedContext:
    device = torch.device(requested_device)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size < 1:
        raise ValueError(f"WORLD_SIZE must be positive, got {world_size}.")
    if world_size == 1:
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA was requested but is unavailable.")
            # torch.cuda.set_device() needs an explicit index; the CLI default
            # `cuda` is a valid torch.device for tensor placement but not here.
            if device.index is None:
                device = torch.device("cuda", 0)
            torch.cuda.set_device(device)
        return DistributedContext(device, 0, 1, 0)

    required_environment = ("RANK", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT")
    missing = [key for key in required_environment if key not in os.environ]
    if missing:
        raise RuntimeError(
            "Distributed training requires torchrun environment variables; "
            f"missing {', '.join(missing)}."
        )
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if rank < 0 or rank >= world_size:
        raise ValueError(f"RANK={rank} is outside WORLD_SIZE={world_size}.")

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA distributed training was requested but CUDA is unavailable.")
        if local_rank >= torch.cuda.device_count():
            raise RuntimeError(
                f"LOCAL_RANK={local_rank} but only {torch.cuda.device_count()} CUDA device(s) are visible."
            )
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        backend = "nccl"
    else:
        backend = "gloo"

    if not dist.is_available():
        raise RuntimeError("This PyTorch installation does not include torch.distributed.")
    if not dist.is_initialized():
        dist.init_process_group(backend=backend, init_method="env://")
    return DistributedContext(device, rank, world_size, local_rank)


def destroy_distributed(context: DistributedContext) -> None:
    if context.enabled and dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def distributed_mean_loss(
    local_numerator: torch.Tensor,
    local_denominator: torch.Tensor,
) -> torch.Tensor:
    """Scale a local loss contribution for DDP's gradient averaging."""
    denominator = local_denominator.detach().to(
        device=local_numerator.device,
        dtype=local_numerator.dtype,
    ).clone()
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(denominator, op=dist.ReduceOp.SUM)
        return local_numerator * dist.get_world_size() / denominator.clamp_min(1)
    return local_numerator / denominator.clamp_min(1)


def all_reduce_mean(values: torch.Tensor) -> torch.Tensor:
    result = values.detach().clone()
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(result, op=dist.ReduceOp.SUM)
        result /= dist.get_world_size()
    return result
