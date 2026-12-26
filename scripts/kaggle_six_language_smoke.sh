#!/usr/bin/env bash
set -euo pipefail

# Select about one hour from each of the six Kaggle datasets, extend a COPY of
# the project vocabulary from their transcript characters, validate grapheme
# coverage and probe IPA conversion, then run a short HCFM training smoke test.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
BUNDLE="${BUNDLE:-/kaggle/working/stage2_bundle/six_language_smoke}"
BASE_VOCAB="${BASE_VOCAB:-$PROJECT_ROOT/src/vocab_full_ipa.txt}"
MANIFEST="$BUNDLE/train_manifest_1h_each.csv"
VOCAB="$BUNDLE/vocab_full_ipa.txt"
CONFIG="$BUNDLE/config_six_language_smoke.yaml"
CALIBRATION="$BUNDLE/calibration"
CACHE="$BUNDLE/cache"
CHECKPOINTS="$BUNDLE/checkpoints"
TARGET_SECONDS="${TARGET_SECONDS:-3600}"
TRAIN_GPUS="${TRAIN_GPUS:-2}"
TRAIN_STEPS="${TRAIN_STEPS:-20}"

cd "$PROJECT_ROOT"
mkdir -p "$BUNDLE" "$CHECKPOINTS"

# phonemizer is a Python dependency; its eSpeak NG shared library is a system
# dependency and cannot be installed by pip. Kaggle images are Debian based.
if ! command -v espeak-ng >/dev/null 2>&1; then
  if ! command -v apt-get >/dev/null 2>&1; then
    echo "eSpeak NG is missing and apt-get is unavailable; install eSpeak NG before continuing." >&2
    exit 1
  fi
  apt-get update -qq
  apt-get install -y -qq espeak-ng libespeak-ng1
fi
command -v espeak-ng >/dev/null 2>&1 || { echo "eSpeak NG installation failed." >&2; exit 1; }

# Keep Kaggle's CUDA Torch build and repair Torchaudio to the matching wheel.
"$PYTHON" -m pip install -q datasets soundfile
"$PYTHON" -m pip install -q -e '.[train]'
TORCH_VERSION="$("$PYTHON" -c 'import torch; print(torch.__version__.split("+", 1)[0])')"
TORCH_INDEX="$("$PYTHON" -c 'import torch; cuda=torch.version.cuda; print("https://download.pytorch.org/whl/" + ("cu" + cuda.replace(".", "") if cuda else "cpu"))')"
"$PYTHON" -m pip install -q --force-reinstall --no-deps \
  --index-url "$TORCH_INDEX" "torchaudio==$TORCH_VERSION"
"$PYTHON" -c 'import torch, torchaudio; print("Torch/Torchaudio:", torch.__version__, torchaudio.__version__); assert torch.__version__.split("+", 1)[0] == torchaudio.__version__.split("+", 1)[0]'

"$PYTHON" - "$PROJECT_ROOT" "$BASE_VOCAB" "$BUNDLE" "$TARGET_SECONDS" <<'PY'
from __future__ import annotations

import csv
import json
import random
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import soundfile as sf
from datasets import Dataset

project_root = Path(sys.argv[1])
base_vocab_path = Path(sys.argv[2])
bundle = Path(sys.argv[3])
target_seconds = float(sys.argv[4])
if target_seconds <= 0:
    raise SystemExit("TARGET_SECONDS must be positive")

input_roots = [
    Path("/kaggle/input/datasets/lavishchauhan5555/indicvoices-r-f5tts"),
    Path("/kaggle/input/datasets/lavishchauhan5555/vaani-tribal-f5tts"),
]
folder_to_language = {
    "bodo": "bd",
    "manipuri": "mn",
    "santali": "st",
    "chakma": "ck",
    "garo": "gr",
    "nagamese": "ng",
}
required_languages = set(folder_to_language.values())
missing_roots = [str(root) for root in input_roots if not root.is_dir()]
if missing_roots:
    raise SystemExit("Missing Kaggle input roots:\n  " + "\n  ".join(missing_roots))
raw_files = sorted(path for root in input_roots for path in root.rglob("raw.arrow"))
if not raw_files:
    raise SystemExit("No raw.arrow files found under the configured input roots.")

files_by_language: dict[str, list[Path]] = {code: [] for code in required_languages}
for arrow_path in raw_files:
    code = folder_to_language.get(arrow_path.parent.name.lower())
    if code:
        files_by_language[code].append(arrow_path)
    else:
        print(f"Ignoring unrecognized language folder: {arrow_path}")
missing = sorted(code for code, paths in files_by_language.items() if not paths)
if missing:
    raise SystemExit(f"Missing raw.arrow files for language codes: {missing}")


def normalize_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split())


def resolve_audio(raw_value: object, arrow_path: Path) -> Path:
    if isinstance(raw_value, dict):
        raw_value = raw_value.get("path")
    if not isinstance(raw_value, str) or not raw_value.strip():
        raise ValueError(f"No audio_path string in {arrow_path}: {raw_value!r}")
    raw_path = Path(raw_value)
    candidates = []
    if raw_path.is_absolute():
        candidates.append(raw_path)
    else:
        candidates.extend((arrow_path.parent / raw_path, arrow_path.parent / "wavs" / raw_path))
    candidates.append(arrow_path.parent / "wavs" / raw_path.name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Audio file {raw_value!r} referenced by {arrow_path} was not found. "
        f"Checked: {[str(p) for p in candidates]}"
    )


def transcript_column(dataset: Dataset, arrow_path: Path) -> str:
    for name in ("text", "transcription", "transcript", "sentence", "normalized_text"):
        if name in dataset.column_names:
            return name
    raise ValueError(f"No transcript column in {arrow_path}; columns={dataset.column_names}")


def audio_column(dataset: Dataset, arrow_path: Path) -> str:
    for name in ("audio_path", "wav_path", "audio", "path", "file"):
        if name in dataset.column_names:
            return name
    raise ValueError(f"No audio path column in {arrow_path}; columns={dataset.column_names}")

selected_rows: list[dict[str, object]] = []
rows_seen = Counter()
rows_selected = Counter()
seconds_selected = Counter()
all_text_characters: set[str] = set()
ipa_probe_texts: dict[str, list[str]] = {code: [] for code in required_languages}

# Scan every transcript for the vocabulary. Only retain approximately one hour
# of audio per language in the training manifest.
for code in sorted(required_languages):
    for arrow_path in files_by_language[code]:
        dataset = Dataset.from_file(str(arrow_path))
        text_key = transcript_column(dataset, arrow_path)
        audio_key = audio_column(dataset, arrow_path)
        duration_key = "duration" if "duration" in dataset.column_names else None
        print(f"{code}: {arrow_path} | rows={len(dataset)} | text={text_key} | audio={audio_key}")
        for index, row in enumerate(dataset):
            raw_text = row.get(text_key)
            if not isinstance(raw_text, str) or not raw_text.strip():
                raise ValueError(f"Empty/non-text transcript at row {index} in {arrow_path}")
            text = normalize_text(raw_text)
            rows_seen[code] += 1
            all_text_characters.update(text)
            if len(ipa_probe_texts[code]) < 3:
                ipa_probe_texts[code].append(text)
            if seconds_selected[code] >= target_seconds:
                continue
            audio_path = resolve_audio(row.get(audio_key), arrow_path)
            duration_value = row.get(duration_key) if duration_key else None
            duration = float(duration_value) if duration_value is not None else float(sf.info(audio_path).duration)
            if duration <= 0:
                raise ValueError(f"Non-positive audio duration at {audio_path}: {duration}")
            selected_rows.append({"audio": str(audio_path), "text": text, "language": code})
            rows_selected[code] += 1
            seconds_selected[code] += duration
    if seconds_selected[code] < target_seconds:
        raise SystemExit(
            f"{code} has only {seconds_selected[code] / 60:.1f} minutes of usable audio; "
            f"need about {target_seconds / 60:.1f} minutes."
        )

manifest_path = bundle / "train_manifest_1h_each.csv"
with manifest_path.open("w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=("audio", "text", "language"))
    writer.writeheader()
    writer.writerows(selected_rows)

# Copy the base vocabulary first, then append missing transcript characters.
base_tokens = base_vocab_path.read_text(encoding="utf-8-sig").splitlines()
if not base_tokens or any(token == "" for token in base_tokens):
    raise SystemExit(f"Base vocabulary has blank entries: {base_vocab_path}")
if len(base_tokens) != len(set(base_tokens)):
    raise SystemExit(f"Base vocabulary has duplicate tokens: {base_vocab_path}")
vocab_path = bundle / "vocab_full_ipa.txt"
existing_tokens = set(base_tokens)
new_characters = sorted(all_text_characters - existing_tokens, key=ord)
with vocab_path.open("w", encoding="utf-8", newline="\n") as stream:
    stream.write("\n".join(base_tokens))
    stream.write("\n")
    for character in new_characters:
        stream.write(character + "\n")

# Verify the same one-codepoint grapheme mode used by HCFM can encode every
# transcript character without falling back to <pad>.
final_vocab_tokens = set(vocab_path.read_text(encoding="utf-8-sig").splitlines())
missing_characters = sorted(all_text_characters - final_vocab_tokens, key=ord)
if missing_characters:
    raise SystemExit(f"Vocabulary validation failed; missing characters: {missing_characters!r}")

ipa_validation: dict[str, dict[str, object]] = {}
try:
    sys.path.insert(0, str(project_root / "src"))
    from hcfm_tts.data.text import phonemize_text, tokenize_ipa_v6
    from phonemizer.backend import EspeakBackend
    supported_ipa_languages = EspeakBackend.supported_languages()
except Exception as exc:
    for code in required_languages:
        ipa_validation[code] = {"status": "unavailable", "reason": f"IPA backend initialization failed: {exc}"}
else:
    vocab_tokens = set(base_tokens) | set(new_characters)
    for code in sorted(required_languages):
        sample_results = []
        if code not in supported_ipa_languages:
            ipa_validation[code] = {
                "status": "not_verified",
                "samples_checked": 0,
                "results": [{
                    "status": "unsupported_language",
                    "reason": f"Installed eSpeak NG has no voice for language code {code!r}.",
                    "available_voice_count": len(supported_ipa_languages),
                }],
            }
            continue
        for sample in ipa_probe_texts[code]:
            try:
                ipa = phonemize_text(sample, language=code, ipa_backend="phonemizer")
                tokens = tokenize_ipa_v6(ipa)
                missing_ipa = sorted(set(tokens) - vocab_tokens)
                sample_results.append({
                    "status": "ok" if not missing_ipa else "ipa_token_oov",
                    "missing_ipa_tokens": missing_ipa[:40],
                    "sample": sample[:100],
                })
            except Exception as exc:
                sample_results.append({
                    "status": "unsupported_or_error",
                    "reason": f"{type(exc).__name__}: {exc}",
                    "sample": sample[:100],
                })
                break
        all_ok = bool(sample_results) and all(result["status"] == "ok" for result in sample_results)
        ipa_validation[code] = {
            "status": "ok" if all_ok else "not_verified",
            "samples_checked": len(sample_results),
            "results": sample_results,
        }

report = {
    "training_frontend": "grapheme (character-level); IPA probes are diagnostic only",
    "target_seconds_per_language": target_seconds,
    "base_vocab": str(base_vocab_path),
    "extended_vocab": str(vocab_path),
    "manifest": str(manifest_path),
    "language_codes": sorted(required_languages),
    "rows_scanned_by_language": dict(sorted(rows_seen.items())),
    "rows_selected_by_language": dict(sorted(rows_selected.items())),
    "selected_seconds_by_language": {k: float(v) for k, v in sorted(seconds_selected.items())},
    "base_vocab_size": len(base_tokens),
    "characters_added": len(new_characters),
    "character_coverage": "pass",
    "ipa_validation": ipa_validation,
}
report_path = bundle / "six_language_validation.json"
report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"Manifest: {manifest_path}")
print(f"Copied and extended vocab: {vocab_path} (+{len(new_characters)} characters)")
print(f"Validation report: {report_path}")
for code in sorted(required_languages):
    print(f"{code}: selected {rows_selected[code]} rows, {seconds_selected[code] / 3600:.3f} hours")
    print(f"{code}: IPA probe {ipa_validation[code]['status']}")
PY

"$PYTHON" - "$PROJECT_ROOT/config.yaml" "$CONFIG" "$VOCAB" <<'PY'
import sys
from pathlib import Path
import yaml
source, target, vocab_path = map(Path, sys.argv[1:])
config = yaml.safe_load(source.read_text(encoding="utf-8"))
model = config["model"]
model["vocab_path"] = str(vocab_path.resolve())
model["languages"] = list(dict.fromkeys([*(model.get("languages") or []), "bd", "mn", "st", "ck", "gr", "ng"]))
# The smoke run uses character input. Installing eSpeak does not add G2P voices
# for languages that eSpeak itself does not support; those probes remain explicit
# in the report and must not be presented as validated IPA.
train = config["train"]
train["ipa_backend"] = "grapheme"
train["mixed_precision"] = "fp16"
train["batch_size"] = 1
train.pop("batch_size_frames", None)
train.pop("max_samples", None)
train["freeze_pretrained"] = True
train["warmup_steps"] = 2
train["log_every"] = 1
train["save_every"] = 10
train["num_workers"] = 2
train["lora_enabled"] = True
train["lora_rank"] = 8
train["lora_alpha"] = 16
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
print(f"Wrote smoke config: {target}")
print("Training language IDs:", ", ".join(model["languages"]))
print("Training frontend: grapheme; IPA capability results are in six_language_validation.json")
PY

"$PYTHON" -c 'import torch; n=torch.cuda.device_count(); print("Visible CUDA GPUs:", n); assert torch.cuda.is_available() and n >= 2, "Enable Kaggle GPU T4 x2"'

"$PYTHON" scripts/calibrate_hcfm.py \
  --manifest "$MANIFEST" --output "$CALIBRATION" --config "$CONFIG" \
  --device cuda --max-utterances 24 --jacobian-utterances 2 \
  --jacobian-frames 8 --probes 2

"$PYTHON" -m hcfm_tts.cli prepare \
  --manifest "$MANIFEST" --output "$CACHE" --config "$CONFIG" --device cuda

"$PYTHON" -m torch.distributed.run \
  --standalone --nnodes=1 --nproc_per_node="$TRAIN_GPUS" \
  -m hcfm_tts.cli train \
  --manifest "$MANIFEST" --cache "$CACHE" \
  --calibration "$CALIBRATION/calibration.pt" \
  --output "$CHECKPOINTS" --steps "$TRAIN_STEPS" \
  --config "$CONFIG" --device cuda --freeze-pretrained

echo "Six-language smoke run complete. Checkpoints: $CHECKPOINTS"
echo "Manifest, extended vocab, and validation report: $BUNDLE"
if [[ -f "$CHECKPOINTS/latest.pt" ]]; then
  echo "Latest checkpoint verified: $CHECKPOINTS/latest.pt"
else
  echo "Training finished but latest.pt was not found under $CHECKPOINTS" >&2
  exit 1
fi
