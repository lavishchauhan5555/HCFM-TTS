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
        output_path = output / f"{index:09d}.pt"
        if output_path.is_file():
            continue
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
        }, output_path.with_suffix(output_path.suffix + ".tmp"))
        output_path.with_suffix(output_path.suffix + ".tmp").replace(output_path)
