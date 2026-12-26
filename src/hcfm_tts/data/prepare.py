from __future__ import annotations

import json
from pathlib import Path

import torch

from ..codec.mimi import MimiCodec
from .dataset import ManifestDataset


@torch.inference_mode()
def prepare_dataset(dataset: ManifestDataset, codec: MimiCodec, output: str | Path) -> None:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    sequence_lengths = []
    for index in range(len(dataset)):
        output_path = output / f"{index:09d}.pt"
        if output_path.is_file():
            cached = torch.load(output_path, map_location="cpu", weights_only=False)
            sequence_lengths.append(int(cached["semantic"].shape[-1]))
            continue
        item = dataset[index]
        if "codes" in item:
            continue
        features = codec.encode(item["waveform"].unsqueeze(0))
        sequence_lengths.append(int(features.semantic.shape[-1]))
        torch.save({
            "codes": features.codes.cpu(),
            "semantic": features.semantic.cpu(),
            "semantic_latent": features.semantic_latent.cpu(),
            "tiers": tuple(t.cpu() for t in features.tiers),
            "latent": features.latent.cpu(),
            "samples": int(item["samples"]),
        }, output_path.with_suffix(output_path.suffix + ".tmp"))
        output_path.with_suffix(output_path.suffix + ".tmp").replace(output_path)
    if len(sequence_lengths) != len(dataset):
        raise RuntimeError(
            f"Prepared {len(sequence_lengths)} sequence lengths for {len(dataset)} manifest rows."
        )
    index_path = output / "sequence_lengths.json"
    temporary_index = index_path.with_suffix(".json.tmp")
    temporary_index.write_text(json.dumps(sequence_lengths) + "\n", encoding="utf-8")
    temporary_index.replace(index_path)
