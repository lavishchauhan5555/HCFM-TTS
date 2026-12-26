from __future__ import annotations

import csv
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset


class ManifestDataset(Dataset):
    def __init__(self, manifest: str | Path, cache_dir: str | Path | None = None):
        self.manifest = Path(manifest)
        with self.manifest.open(newline="", encoding="utf-8-sig") as stream:
            self.rows = list(csv.DictReader(stream))
        if not self.rows or not {"audio", "text"}.issubset(self.rows[0]):
            raise ValueError("Manifest must be a CSV with at least 'audio' and 'text' columns.")
        self.cache_dir = Path(cache_dir) if cache_dir else None

    def __len__(self):
        return len(self.rows)

    def audio_path(self, index: int) -> Path:
        path = Path(self.rows[index]["audio"])
        return path if path.is_absolute() else self.manifest.parent / path

    def __getitem__(self, index: int):
        row = self.rows[index]
        if self.cache_dir is not None:
            cached = self.cache_dir / f"{index:09d}.pt"
            if cached.exists():
                item = torch.load(cached, map_location="cpu", weights_only=False)
                item["text"] = row["text"]
                item["language"] = row.get("language", "en") or "en"
                return item
        # Decode WAV/FLAC with SoundFile instead of torchaudio.load. Recent
        # torchaudio releases delegate loading to TorchCodec, whose native
        # libraries may not match Kaggle's CUDA/Python environment.
        samples, sample_rate = sf.read(
            self.audio_path(index), dtype="float32", always_2d=True
        )
        waveform = torch.from_numpy(samples.T.copy())
        if waveform.shape[0] > 1:
            waveform = waveform.mean(0, keepdim=True)
        if sample_rate != 24000:
            waveform = torchaudio.functional.resample(waveform, sample_rate, 24000)
        return {"waveform": waveform, "text": row["text"], "language": row.get("language", "en") or "en",
                "samples": waveform.shape[-1]}


def collate_cached_features(items: list[dict]) -> dict:
    """Pad cached Mimi examples to the longest frame sequence in a batch."""
    if any("tiers" not in item or "semantic" not in item for item in items):
        raise RuntimeError("Cached Mimi features are missing; run hcfm-prepare before training.")
    lengths = [int(item["semantic"].shape[-1]) for item in items]
    max_length = max(lengths)
    semantic = torch.zeros((len(items), max_length), dtype=torch.long)
    valid = torch.zeros((len(items), max_length), dtype=torch.bool)
    tier_batches = [torch.zeros((len(items), max_length, items[0]["tiers"][i].shape[-1])) for i in range(3)]
    for batch_index, (item, length) in enumerate(zip(items, lengths)):
        semantic[batch_index, :length] = item["semantic"].reshape(-1)[:length]
        valid[batch_index, :length] = True
        for tier_index, tier in enumerate(item["tiers"]):
            tier_batches[tier_index][batch_index, :length] = tier.squeeze(0)[:length]
    return {
        "semantic": semantic,
        "tiers": tuple(tier_batches),
        "valid": valid,
        "texts": [item["text"] for item in items],
        "languages": [item.get("language", "en") for item in items],
    }
