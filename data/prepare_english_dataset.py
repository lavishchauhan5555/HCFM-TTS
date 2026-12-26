#!/usr/bin/env python3
"""Download a small English LibriSpeech subset and export HCFM audio + CSV."""
from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import soundfile as sf
from datasets import Audio, load_dataset


def audio_bytes(audio: dict) -> bytes:
    if audio.get("bytes") is not None:
        return audio["bytes"]
    if audio.get("path"):
        return Path(audio["path"]).read_bytes()
    raise ValueError("Dataset row has no encoded audio or audio path.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/english_librispeech_3h"))
    parser.add_argument("--target-hours", type=float, default=3.0)
    args = parser.parse_args()
    if not 2.0 <= args.target_hours <= 4.0:
        parser.error("--target-hours must be between 2 and 4 hours")

    output = args.output.resolve()
    audio_dir = output / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest = output / "train_manifest.csv"
    dataset = load_dataset("openslr/librispeech_asr", "clean", split="train.100", streaming=True)
    dataset = dataset.cast_column("audio", Audio(decode=False))

    seconds_total = 0.0
    rows = 0
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("audio", "text", "language"))
        for item in dataset:
            text = str(item.get("text", item.get("transcription", ""))).strip()
            if not text:
                continue
            encoded = audio_bytes(item["audio"])
            samples, sample_rate = sf.read(io.BytesIO(encoded), dtype="float32", always_2d=True)
            duration = len(samples) / sample_rate
            destination = audio_dir / f"{rows:06d}.wav"
            sf.write(destination, samples, sample_rate, subtype="PCM_16")
            writer.writerow((f"audio/{destination.name}", text, "en"))
            rows += 1
            seconds_total += duration
            if seconds_total >= args.target_hours * 3600:
                break

    actual_hours = seconds_total / 3600
    if actual_hours < args.target_hours:
        raise RuntimeError(
            f"LibriSpeech train.100 yielded {actual_hours:.2f} hours; "
            f"requested {args.target_hours:.2f}. The partial export is at {output}."
        )
    (output / "SOURCE.txt").write_text(
        "Dataset: openslr/librispeech_asr, clean/train.100\n"
        "Dataset card/license: https://huggingface.co/datasets/openslr/librispeech_asr (CC BY 4.0)\n"
        f"Rows: {rows}\nAudio duration: {actual_hours:.3f} hours\n",
        encoding="utf-8",
    )
    print(f"Exported {rows} utterances ({actual_hours:.3f} hours)")
    print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()


