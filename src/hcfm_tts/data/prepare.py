from __future__ import annotations

from pathlib import Path

import torch

from ..codec.mimi import MimiCodec
from .dataset import ManifestDataset


@torch.inference_mode()
def prepare_dataset(dataset: ManifestDataset, codec: MimiCodec, output: str | Path) -> None:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for index in range(len(dataset)):
        item = dataset[index]
        if "codes" in item:
            continue
        features = codec.encode(item["waveform"].unsqueeze(0))
        torch.save({
            "codes": features.codes.cpu(),
            "semantic": features.semantic.cpu(),
            "semantic_latent": features.semantic_latent.cpu(),
            "tiers": tuple(t.cpu() for t in features.tiers),
            "latent": features.latent.cpu(),
            "samples": int(item["samples"]),
        }, output / f"{index:09d}.pt")
