import runpy
import socket
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DistributedSampler, TensorDataset

_distributed_module = runpy.run_path(
    str(Path(__file__).parents[1] / "src" / "hcfm_tts" / "training" / "distributed.py")
)
distributed_mean_loss = _distributed_module["distributed_mean_loss"]
initialize_distributed = _distributed_module["initialize_distributed"]
destroy_distributed = _distributed_module["destroy_distributed"]


def _ddp_normalized_loss_worker(rank, port, result_dir):
    import os

    os.environ.update({
        "WORLD_SIZE": "2",
        "RANK": str(rank),
        "LOCAL_RANK": str(rank),
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(port),
    })
    context = initialize_distributed("cpu")
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    model = DistributedDataParallel(model)

    count = 1 if rank == 0 else 3
    target = torch.tensor([[0.0 if rank == 0 else 2.0]])
    prediction = model(torch.ones((1, 1)))
    numerator = (prediction - target).square().sum() * count
    loss = distributed_mean_loss(numerator, torch.tensor(float(count)))
    loss.backward()
    torch.save(model.module.weight.grad, f"{result_dir}/gradient_{rank}.pt")
    destroy_distributed(context)


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo is unavailable")
def test_ddp_loss_uses_global_denominator(tmp_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(
        _ddp_normalized_loss_worker,
        args=(port, str(tmp_path)),
        nprocs=2,
        join=True,
    )

    rank_gradients = [
        torch.load(tmp_path / f"gradient_{rank}.pt", weights_only=True)
        for rank in range(2)
    ]
    for gradient in rank_gradients:
        assert gradient.item() == pytest.approx(-1.0)


def test_distributed_sampler_gives_each_rank_equal_work():
    dataset = TensorDataset(torch.arange(5))
    samplers = [
        DistributedSampler(dataset, num_replicas=2, rank=rank, shuffle=True, seed=7)
        for rank in range(2)
    ]

    rank_indices = [list(sampler) for sampler in samplers]

    assert len(rank_indices[0]) == len(rank_indices[1])
    assert rank_indices[0] != rank_indices[1]
    assert sum(map(len, rank_indices)) > len(dataset)
    assert set(rank_indices[0] + rank_indices[1]) == set(range(5))
