#!/usr/bin/env bash
#PBS -N hcfm_stage1_4lang
#PBS -P ee
#PBS -q scai_q
#PBS -l select=1:ncpus=32:mpiprocs=1:ngpus=2:centos=amdepyc
#PBS -l walltime=168:00:00
#PBS -j oe
set -Eeuo pipefail

# One-node, two-A100 PBS job for Stage 1 HCFM training. This script is meant
# to be copied to $HOME and submitted with qsub; it clones/updates the project,
# downloads only enough X-Voice shards to select ~500 h per language, prepares
# calibration/cache on $SCRATCH, and stores run config/checkpoints in $HOME.
#
# Override site/job choices when submitting, for example:
#   qsub -P ee -q scai_q -l select=1:ncpus=32:mpiprocs=1:ngpus=2:centos=amdepyc \
#     -l walltime=168:00:00 ~/pragya_stage1_4lang.sh

readonly DATASET_REPO="XRXRX/X-Voice-Dataset-Train"
readonly MODEL_REPO_URL="https://github.com/lavishchauhan5555/HCFM-TTS.git"
readonly TARGET_LANGUAGES="en de ko es"
readonly TARGET_HOURS="500"
readonly TARGET_STEPS="200000"

SCRATCH="${SCRATCH:-/home/ee/visitor/lavishch.visitor/scratch}"
HF_HOME="${HF_HOME:-${SCRATCH}/hf_cache}"
PROJECT_ROOT="${HOME}/HCFM-TTS"
RUN_ROOT="${PROJECT_ROOT}/runs/stage1_en_de_ko_es_500h"
DATA_ROOT="${SCRATCH}/datasets/xvoice_en_de_ko_es_500h"
RAW_ROOT="${DATA_ROOT}/raw_audio"
WAV_ROOT="${DATA_ROOT}/wavs_24k"
MANIFEST="${DATA_ROOT}/train_manifest.csv"
DATA_READY="${DATA_ROOT}/.data_ready"
CACHE_ROOT="${SCRATCH}/hcfm_cache/stage1_en_de_ko_es_500h"
CALIBRATION_ROOT="${SCRATCH}/hcfm_calibration/stage1_en_de_ko_es_500h"
CONFIG_PATH="${RUN_ROOT}/config_stage1.yaml"
VOCAB_PATH="${RUN_ROOT}/vocab_grapheme.txt"
CHECKPOINT_ROOT="${RUN_ROOT}/checkpoints"
PYTHON_MODULE="${PYTHON_MODULE:-apps/anaconda/3}"
BATCH_SIZE_PER_GPU="${BATCH_SIZE_PER_GPU:-64}"
# Frame budget is measured on the HCFM/Mimi sequence after codec preparation.
FRAME_BUDGET_PER_GPU="${FRAME_BUDGET_PER_GPU:-38400}"
GRAD_ACCUMULATION="${GRAD_ACCUMULATION:-1}"
NUM_WORKERS="${NUM_WORKERS:-8}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-2}"
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"

export SCRATCH HF_HOME
export HF_HUB_CACHE="${HF_HOME}/hub"
export TORCH_HOME="${SCRATCH}/torch_cache"
export PIP_CACHE_DIR="${SCRATCH}/pip_cache"
export TMPDIR="${SCRATCH}/tmp"
export PYTHONUNBUFFERED=1
# DDP uses 8 DataLoader workers per rank; keep each CPU worker single-threaded
# so two ranks do not oversubscribe the 32 allocated CPU cores.
export OMP_NUM_THREADS=1

mkdir -p "$SCRATCH" "$HF_HOME" "$HF_HUB_CACHE" "$TORCH_HOME" \
  "$PIP_CACHE_DIR" "$TMPDIR" "$DATA_ROOT" "$RUN_ROOT" \
  "$CACHE_ROOT" "$CALIBRATION_ROOT" "$CHECKPOINT_ROOT"

if [[ -n "${PBS_O_WORKDIR:-}" ]]; then
  cd "$PBS_O_WORKDIR"
fi

echo "PBS job: ${PBS_JOBID:-not submitted through PBS}"
echo "SCRATCH=$SCRATCH"
echo "HF_HOME=$HF_HOME"
echo "Project=$PROJECT_ROOT"
echo "Run outputs=$RUN_ROOT"
df -h "$SCRATCH" "$HOME" || true

# IITD Pragya provides Python through modules. Keep this optional so users can
# set PYTHON_MODULE to the module version available to their account.
if type module >/dev/null 2>&1; then
  module load "$PYTHON_MODULE" || {
    echo "Could not load Python module '$PYTHON_MODULE'; using python3 from PATH." >&2
  }
fi

if [[ ! -d "$PROJECT_ROOT/.git" ]]; then
  git clone --branch main --depth 1 "$MODEL_REPO_URL" "$PROJECT_ROOT"
else
  if [[ -n "$(git -C "$PROJECT_ROOT" status --porcelain)" ]]; then
    echo "Project checkout has local changes; refusing to overwrite them: $PROJECT_ROOT" >&2
    exit 2
  fi
  git -C "$PROJECT_ROOT" pull --ff-only origin main
fi

VENV_ROOT="${HOME}/.venvs/hcfm_tts_stage1"
if [[ ! -x "$VENV_ROOT/bin/python" ]]; then
  python3 -m venv "$VENV_ROOT"
fi
PYTHON="$VENV_ROOT/bin/python"
"$PYTHON" -m pip install --upgrade pip
"$PYTHON" -m pip install -e "${PROJECT_ROOT}[train]"
"$PYTHON" -m pip install imageio-ffmpeg
if command -v ffmpeg >/dev/null 2>&1; then
  export FFMPEG_BIN="$(command -v ffmpeg)"
else
  export FFMPEG_BIN="$("$PYTHON" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
fi

if [[ ! -f "$DATA_READY" ]]; then
  echo "Downloading metadata and selecting ${TARGET_HOURS} hours for each language."
  "$PYTHON" - "$DATASET_REPO" "$DATA_ROOT" "$RAW_ROOT" "$WAV_ROOT" \
    "$MANIFEST" "$TARGET_HOURS" $TARGET_LANGUAGES <<'PY'
from __future__ import annotations

import csv
import hashlib
import os
import sqlite3
import subprocess
import sys
import tarfile
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

repo, data_root_s, raw_root_s, wav_root_s, manifest_s, hours_s, *languages = sys.argv[1:]
data_root = Path(data_root_s)
raw_root = Path(raw_root_s)
wav_root = Path(wav_root_s)
manifest_path = Path(manifest_s)
target_seconds = float(hours_s) * 3600
metadata_root = data_root / "metadata"
download_root = data_root / "downloaded_shards"
metadata_root.mkdir(parents=True, exist_ok=True)
download_root.mkdir(parents=True, exist_ok=True)
raw_root.mkdir(parents=True, exist_ok=True)
wav_root.mkdir(parents=True, exist_ok=True)

api = HfApi()
repo_files = api.list_repo_files(repo_id=repo, repo_type="dataset")

def norm_path(value: str) -> str:
    return value.strip().replace("\\", "/").lstrip("./")

def normalized_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split())

def pick_column(columns: dict[str, str], candidates: tuple[str, ...]) -> str | None:
    for candidate in candidates:
        if candidate in columns:
            return columns[candidate]
    return None

db_path = data_root / "metadata_index.sqlite3"
db = sqlite3.connect(db_path)
db.execute("PRAGMA journal_mode=WAL")
db.execute("PRAGMA synchronous=NORMAL")
db.execute("CREATE TABLE IF NOT EXISTS records(path TEXT PRIMARY KEY, basename TEXT, text TEXT, duration REAL)")
db.execute("CREATE INDEX IF NOT EXISTS records_basename_idx ON records(basename)")

for language in languages:
    metadata_files = sorted(
        name for name in repo_files
        if name.startswith(f"data/csvs/metadata_{language}_") and name.endswith(".csv")
    )
    tar_files = sorted(
        name for name in repo_files
        if name.startswith(f"data/tars/{language}/") and name.endswith(".tar")
    )
    if not metadata_files:
        raise SystemExit(f"No data/csvs metadata CSVs found for {language} in {repo}.")
    if not tar_files:
        raise SystemExit(f"No data/tars/{language}/*.tar shards found in {repo}.")
    print(f"{language}: {len(metadata_files)} metadata CSV(s), {len(tar_files)} tar shard(s)", flush=True)

    # Index metadata on disk instead of holding multi-gigabyte language CSVs in RAM.
    for remote_csv in metadata_files:
        local_csv = Path(hf_hub_download(
            repo_id=repo,
            filename=remote_csv,
            repo_type="dataset",
            local_dir=str(metadata_root),
        ))
        with local_csv.open("r", encoding="utf-8-sig", errors="replace", newline="") as stream:
            header = stream.readline()
            delimiter = "|" if header.count("|") > header.count(",") else ","
            stream.seek(0)
            reader = csv.DictReader(stream, delimiter=delimiter)
            if not reader.fieldnames:
                raise SystemExit(f"Missing CSV header in {local_csv}")
            columns = {name.strip().lower(): name for name in reader.fieldnames if name}
            path_col = pick_column(columns, ("file_path", "filepath", "audio_path", "audio", "file_name", "filename"))
            text_col = pick_column(columns, ("text", "transcript", "transcription", "sentence"))
            duration_col = pick_column(columns, ("duration", "duration_s", "duration_sec", "duration (s)"))
            if not path_col or not text_col or not duration_col:
                raise SystemExit(
                    f"CSV needs file_path/text/duration columns: {local_csv}; got {reader.fieldnames}"
                )
            batch = []
            for row in reader:
                file_path = norm_path(row.get(path_col) or "")
                text = normalized_text(row.get(text_col) or "")
                try:
                    duration = float((row.get(duration_col) or "").strip())
                except (TypeError, ValueError):
                    continue
                if not file_path or not text or duration <= 0:
                    continue
                batch.append((file_path, Path(file_path).name, text, duration))
                if len(batch) >= 20000:
                    db.executemany("INSERT OR IGNORE INTO records VALUES (?, ?, ?, ?)", batch)
                    db.commit()
                    batch.clear()
            if batch:
                db.executemany("INSERT OR IGNORE INTO records VALUES (?, ?, ?, ?)", batch)
                db.commit()

    language_raw = raw_root / language
    language_raw.mkdir(parents=True, exist_ok=True)
    selected = []
    total_seconds = 0.0
    seen_paths = set()
    for remote_tar in tar_files:
        if total_seconds >= target_seconds:
            break
        local_tar = Path(hf_hub_download(
            repo_id=repo,
            filename=remote_tar,
            repo_type="dataset",
            local_dir=str(download_root),
        ))
        print(f"{language}: scanning shard {remote_tar}", flush=True)
        try:
            archive = tarfile.open(local_tar, mode="r:*")
        except Exception:
            raise
        with archive:
            for member in archive:
                suffix = Path(member.name).suffix.lower()
                if not member.isfile() or suffix not in {".mp3", ".flac", ".wav", ".ogg", ".opus", ".m4a"}:
                    continue
                member_path = norm_path(member.name)
                candidates = [member_path]
                if member_path.startswith(language + "/"):
                    candidates.append(member_path[len(language) + 1:])
                else:
                    candidates.append(language + "/" + member_path)
                record = None
                for candidate in candidates:
                    record = db.execute(
                        "SELECT path, text, duration FROM records WHERE path=?", (candidate,)
                    ).fetchone()
                    if record:
                        break
                if record is None:
                    by_name = db.execute(
                        "SELECT path, text, duration FROM records WHERE basename=? LIMIT 2",
                        (Path(member_path).name,),
                    ).fetchall()
                    if len(by_name) == 1:
                        record = by_name[0]
                if not record or record[0] in seen_paths:
                    continue
                source_path, text, duration = record
                # Keep the selection close to the requested 500 h; shard download
                # size can exceed it, but only selected clips are retained.
                if total_seconds + duration > target_seconds + 30:
                    continue
                file_hash = hashlib.sha1((language + "/" + source_path).encode("utf-8")).hexdigest()[:20]
                raw_path = language_raw / f"{file_hash}{suffix}"
                extracted = archive.extractfile(member)
                if extracted is None:
                    continue
                with extracted, raw_path.open("wb") as output:
                    while chunk := extracted.read(1024 * 1024):
                        output.write(chunk)
                selected.append((language, str(raw_path), text, float(duration)))
                seen_paths.add(source_path)
                total_seconds += duration
                if total_seconds >= target_seconds:
                    break
        # Free temporary tar disk space after successful scanning/extraction.
        local_tar.unlink(missing_ok=True)
        print(f"{language}: selected {total_seconds / 3600:.2f} h so far", flush=True)

    if total_seconds < target_seconds - 120:
        raise SystemExit(
            f"Only {total_seconds / 3600:.2f} matched hours found for {language}; "
            f"need {target_seconds / 3600:.2f}. Check that the metadata and tar revisions match."
        )
    print(f"{language}: selected {len([r for r in selected if r[0] == language])} clips, {total_seconds / 3600:.3f} h", flush=True)

db.close()

def convert_one(task):
    language, raw_name, text, duration = task
    raw_path = Path(raw_name)
    wav_path = wav_root / language / (raw_path.stem + ".wav")
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    if not wav_path.is_file():
        result = subprocess.run(
            [os.environ["FFMPEG_BIN"], "-nostdin", "-v", "error", "-y", "-i", str(raw_path),
             "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(wav_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        if result.returncode:
            wav_path.unlink(missing_ok=True)
            return None, f"{raw_path}: {result.stderr[-500:]}"
    raw_path.unlink(missing_ok=True)
    return (str(wav_path.resolve()), text, language, duration), None

manifest_path.parent.mkdir(parents=True, exist_ok=True)
workers = int(os.environ.get("DATA_PREP_WORKERS", "24"))
manifest_tmp = manifest_path.with_suffix(".csv.tmp")
seconds_by_language = {language: 0.0 for language in languages}
failures = []
with manifest_tmp.open("w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=("audio", "text", "language"))
    writer.writeheader()
    # Limit queued ffmpeg tasks so hundreds of thousands of utterances do not
    # become hundreds of thousands of pending futures in memory.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, len(selected), 256):
            batch = selected[offset:offset + 256]
            for result, error in pool.map(convert_one, batch):
                if error:
                    failures.append(error)
                elif result:
                    audio, text, language, duration = result
                    writer.writerow({"audio": audio, "text": text, "language": language})
                    seconds_by_language[language] += duration
            if offset and offset % 25600 == 0:
                print(f"Converted {offset}/{len(selected)} selected clips", flush=True)

short = {
    language: seconds / 3600
    for language, seconds in seconds_by_language.items()
    if seconds < target_seconds / 3600 - (120 / 3600)
}
if short:
    manifest_tmp.unlink(missing_ok=True)
    print("Audio conversion failures (first 10):", *failures[:10], sep="\n", file=sys.stderr)
    raise SystemExit(f"Converted audio is short of 500 h for language(s): {short}")
manifest_tmp.replace(manifest_path)
print("Wrote manifest:", manifest_path)
for language, seconds in seconds_by_language.items():
    print(f"{language}: {seconds / 3600:.3f} h in manifest")
PY
  touch "$DATA_READY"
else
  echo "Reusing prepared 500-hour-per-language dataset: $MANIFEST"
fi

# Use the project vocabulary you specified as the base, then extend a run copy
# with any missing NFKC-normalized transcript code points. This preserves the
# repository file and prevents grapheme OOV fallback in the selected data.
if [[ ! -s "$VOCAB_PATH" ]]; then
  "$PYTHON" - "$PROJECT_ROOT/src/vocab_full_ipa.txt" "$MANIFEST" "$VOCAB_PATH" <<'PY'
from __future__ import annotations
import csv
import sys
import unicodedata
from pathlib import Path

base_path, manifest_path, output_path = map(Path, sys.argv[1:4])
base = base_path.read_text(encoding="utf-8-sig").splitlines()
if not base or len(base) != len(set(base)) or any(token == "" for token in base):
    raise SystemExit(f"Invalid project vocabulary: {base_path}")
characters = set()
with Path(manifest_path).open(newline="", encoding="utf-8-sig") as stream:
    for row in csv.DictReader(stream):
        characters.update(" ".join(unicodedata.normalize("NFKC", row["text"]).split()))
added = sorted(characters - set(base), key=ord)
output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text("\n".join([*base, *added]) + "\n", encoding="utf-8")
print(f"Base project vocab: {base_path}")
print(f"Wrote run grapheme vocab: {output_path}; base={len(base)}, added={len(added)}, total={len(base)+len(added)}")
PY
fi

# Produce one immutable run config with explicit absolute paths and all target
# language IDs. English/German/Spanish/Korean are in the pinned X-Voice source
# language order, so checkpoint language embeddings remain correctly aligned.
"$PYTHON" - "$PROJECT_ROOT/config.yaml" "$CONFIG_PATH" "$VOCAB_PATH" \
  "$BATCH_SIZE_PER_GPU" "$FRAME_BUDGET_PER_GPU" "$GRAD_ACCUMULATION" \
  "$NUM_WORKERS" "$PREFETCH_FACTOR" <<'PY'
import sys
from pathlib import Path
import yaml

source, target, vocab = map(Path, sys.argv[1:4])
batch_size, frame_budget, accumulation, workers, prefetch_factor = map(int, sys.argv[4:9])
config = yaml.safe_load(source.read_text(encoding="utf-8"))
model = config["model"]
required = ["en", "de", "ko", "es"]
languages = list(model.get("languages") or [])
missing = [code for code in required if code not in languages]
if missing:
    languages.extend(missing)
model["languages"] = languages
source_languages = list(model.get("xvoice_hf_languages") or [])
if any(code not in source_languages for code in required):
    raise SystemExit(f"Pinned X-Voice source language list is missing target IDs: {required}")
model["vocab_path"] = str(vocab.resolve())
train = config["train"]
train.update({
    "ipa_backend": "grapheme",
    "batch_size": batch_size,
    "batch_size_frames": frame_budget,
    "max_samples": batch_size,
    "gradient_accumulation_steps": accumulation,
    "num_workers": workers,
    "persistent_workers": workers > 0,
    "prefetch_factor": prefetch_factor,
    "mixed_precision": "bf16",
    "freeze_pretrained": False,
    "lora_enabled": True,
    "lora_rank": 16,
    "lora_alpha": 32,
    "save_every": 1000,
    "log_every": 50,
})
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
print(f"Wrote config: {target}")
print(f"Frontend=grapheme, languages={required}, frame budget/GPU={frame_budget} Mimi frames, max samples/GPU={batch_size}, accumulation={accumulation}, workers/GPU={workers}, prefetch={prefetch_factor}")
print("freeze_pretrained=False; LoRA enabled (base backbone remains trainable as requested).")
PY

NPROC_PER_NODE="$("$PYTHON" -c 'import torch; n=torch.cuda.device_count(); print(n); assert n >= 2, f"Expected two allocated A100 GPUs, saw {n}"')"
echo "Distributed workers / A100 GPUs: $NPROC_PER_NODE"
"$PYTHON" -c 'import torch; print("PyTorch", torch.__version__, "CUDA", torch.version.cuda); [print(i, torch.cuda.get_device_name(i), round(torch.cuda.get_device_properties(i).total_memory / 2**30), "GiB") for i in range(torch.cuda.device_count())]; assert torch.cuda.is_available()'

CALIBRATION_FILE="${CALIBRATION_ROOT}/calibration.pt"
if [[ ! -s "$CALIBRATION_FILE" ]]; then
  "$PYTHON" "$PROJECT_ROOT/scripts/calibrate_hcfm.py" \
    --manifest "$MANIFEST" --output "$CALIBRATION_FILE" \
    --config "$CONFIG_PATH" --device cuda \
    --max-utterances 512 --jacobian-utterances 16 --jacobian-frames 32 --probes 8
else
  echo "Reusing calibration: $CALIBRATION_FILE"
fi

if [[ ! -f "${CACHE_ROOT}/.prepared" || ! -s "${CACHE_ROOT}/sequence_lengths.json" ]]; then
  "$PYTHON" -m hcfm_tts.cli prepare \
    --manifest "$MANIFEST" --output "$CACHE_ROOT" \
    --config "$CONFIG_PATH" --device cuda
  touch "${CACHE_ROOT}/.prepared"
else
  echo "Reusing prepared feature cache: $CACHE_ROOT"
fi

LATEST="${CHECKPOINT_ROOT}/latest.pt"
RESUME_ARGS=()
if [[ -s "$LATEST" ]]; then
  CURRENT_STEP="$("$PYTHON" -c 'import sys, torch; print(int(torch.load(sys.argv[1], map_location="cpu", weights_only=False).get("step", 0)))' "$LATEST")"
  echo "Found checkpoint at step $CURRENT_STEP"
  if (( CURRENT_STEP >= TARGET_STEPS )); then
    echo "Target of $TARGET_STEPS steps already reached; checkpoint is $LATEST"
    exit 0
  fi
  RESUME_ARGS=(--resume "$LATEST")
fi

cd "$PROJECT_ROOT"
GPU_LOG="${RUN_ROOT}/gpu_utilization_${PBS_JOBID:-manual}.csv"
GPU_MONITOR_PID=""
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total \
    --format=csv -l 30 > "$GPU_LOG" 2>&1 &
  GPU_MONITOR_PID=$!
  stop_gpu_monitor() {
    kill "$GPU_MONITOR_PID" 2>/dev/null || true
    wait "$GPU_MONITOR_PID" 2>/dev/null || true
  }
  trap stop_gpu_monitor EXIT
  echo "Sampling GPU utilization and memory every 30 s: $GPU_LOG"
fi
"$PYTHON" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$NPROC_PER_NODE" \
  -m hcfm_tts.cli train \
  --manifest "$MANIFEST" --cache "$CACHE_ROOT" \
  --calibration "$CALIBRATION_FILE" --output "$CHECKPOINT_ROOT" \
  --steps "$TARGET_STEPS" --config "$CONFIG_PATH" --device cuda \
  "${RESUME_ARGS[@]}"

if [[ ! -s "$LATEST" ]]; then
  echo "Training ended without a checkpoint at $LATEST" >&2
  exit 4
fi
FINAL_STEP="$("$PYTHON" -c 'import sys, torch; print(int(torch.load(sys.argv[1], map_location="cpu", weights_only=False).get("step", 0)))' "$LATEST")"
echo "Checkpoint saved in home: $LATEST (step=$FINAL_STEP/$TARGET_STEPS)"
if (( FINAL_STEP < TARGET_STEPS )); then
  echo "PBS walltime ended before the target. Submit this same script again; it will resume from latest.pt."
fi
