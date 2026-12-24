"""Export a small LibriSpeech Dataset saved with Hugging Face Datasets."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from datasets import Audio, load_from_disk


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create HCFM audio files and a manifest from saved LibriSpeech validation data."
    )
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=16)
    args = parser.parse_args()
    if args.max_rows < 1:
        parser.error("--max-rows must be at least 1")

    dataset = load_from_disk(str(args.dataset_dir))
    if "audio" not in dataset.column_names or "text" not in dataset.column_names:
        raise ValueError("Saved dataset must have 'audio' and 'text' columns.")
    dataset = dataset.cast_column("audio", Audio(decode=False))

    output = args.output.resolve()
    audio_dir = output / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest = output / "train_manifest.csv"
    count = min(args.max_rows, len(dataset))
    if not count:
        raise ValueError("Saved dataset is empty.")

    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("audio", "text", "language"))
        for index in range(count):
            item = dataset[index]
            audio = item["audio"]
            destination = audio_dir / f"{index:05d}.flac"
            data = audio.get("bytes")
            if data is not None:
                destination.write_bytes(data)
            elif audio.get("path"):
                destination.write_bytes(Path(audio["path"]).read_bytes())
            else:
                raise ValueError(f"Dataset row {index} has no audio bytes or path.")

            text = str(item.get("text", "")).strip()
            if not text:
                destination.unlink()
                continue
            writer.writerow((f"audio/{destination.name}", text, "en"))

    with manifest.open(newline="", encoding="utf-8") as stream:
        written = sum(1 for _ in csv.DictReader(stream))
    if not written:
        raise ValueError("No non-empty transcripts were exported.")

    (output / "SOURCE.txt").write_text(
        "Source: openslr/librispeech_asr, clean configuration, validation split\n"
        f"Rows exported: {written} of {len(dataset)}\n",
        encoding="utf-8",
    )
    print(f"Exported {written} rows to {output}")
    print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()
