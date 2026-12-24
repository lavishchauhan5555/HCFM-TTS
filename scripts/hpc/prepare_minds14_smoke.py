"""Download about one hour of MInDS-14 English audio and write an HCFM manifest."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

from datasets import Audio, load_dataset
import soundfile as sf


def get_audio_bytes(audio: dict) -> bytes:
    data = audio.get("bytes")
    if data is not None:
        return data
    path = audio.get("path")
    if path:
        return Path(path).read_bytes()
    raise ValueError("Dataset row has neither encoded audio bytes nor an audio path.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-hours", type=float, default=1.0)
    args = parser.parse_args()
    if args.target_hours <= 0:
        parser.error("--target-hours must be positive")

    output = args.output.resolve()
    audio_dir = output / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest = output / "train_manifest.csv"
    dataset = load_dataset("PolyAI/minds14", "en-US", split="train")
    dataset = dataset.cast_column("audio", Audio(decode=False))

    total_seconds = 0.0
    written = 0
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("audio", "text", "language"))
        for item in dataset:
            encoded = get_audio_bytes(item["audio"])
            samples, sample_rate = sf.read(io.BytesIO(encoded), dtype="float32", always_2d=True)
            seconds = len(samples) / sample_rate
            destination = audio_dir / f"{written:05d}.wav"
            sf.write(destination, samples, sample_rate, subtype="PCM_16")
            text = str(item.get("transcription", "")).strip()
            if not text:
                destination.unlink()
                continue
            writer.writerow((f"audio/{destination.name}", text, "en"))
            total_seconds += seconds
            written += 1
            if total_seconds >= args.target_hours * 3600:
                break

    if total_seconds < args.target_hours * 3600:
        raise RuntimeError(
            f"Dataset subset only contains {total_seconds / 3600:.2f} hours; "
            f"requested {args.target_hours:.2f} hours."
        )
    (output / "SOURCE.txt").write_text(
        "Source: PolyAI/minds14, en-US training split\n"
        "License: CC BY 4.0 (see https://huggingface.co/datasets/PolyAI/minds14)\n"
        f"Rows: {written}\nAudio duration: {total_seconds / 3600:.3f} hours\n",
        encoding="utf-8",
    )
    print(f"Created {written} rows ({total_seconds / 3600:.3f} hours) in {output}")
    print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()
