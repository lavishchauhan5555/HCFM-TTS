#!/usr/bin/env bash
set -euo pipefail

# ---------- Edit these paths and run settings ----------
SMOKE_TEST=0 # Set to 1 for a quick pipeline check on a manifest containing about 1 hour of audio.
PROJECT_ROOT="/home/ee/visitor/lavishch.visitor/HCFM-TTS" # Repository checkout on PRAGYA.
PYTHON="/home/ee/visitor/lavishch.visitor/venvs/hcfm/bin/python"
ENV_ACTIVATE="" # Optional: /shared/path/to/venv/bin/activate
MANIFEST="/home/ee/visitor/lavishch.visitor/scratch/datasets/librispeech-smoke/train_manifest.csv" # CSV with audio,text,language.
BASE_CONFIG="$PROJECT_ROOT/config.yaml"
RUN_ROOT="/home/ee/visitor/lavishch.visitor/scratch/runs/hcfm_librispeech_smoke"
HF_HOME="/home/ee/visitor/lavishch.visitor/scratch/hf_cache"
HF_DATASETS_CACHE="$HF_HOME/datasets"

# Comma-separated language IDs to add to config.yaml's existing model.languages.
EXTRA_LANGUAGES_CSV=""
VOCAB_PATH="" # Optional custom UTF-8 ipa_v6 vocab. Blank uses the pinned X-Voice vocab from Hugging Face.
TEXT_FRONTEND="grapheme" # Use grapheme for the smoke run; phonemizer needs eSpeak NG.

# LoRA adapts the pretrained DiT transformer blocks. Calibration does not use this setting.
LORA_ENABLED=1
LORA_RANK=8
LORA_ALPHA=16

# Calibration uses all manifest rows when this is 0; otherwise it samples this many.
CALIBRATION_UTTERANCES=8
JACOBIAN_UTTERANCES=2
JACOBIAN_FRAMES=8
CALIBRATION_PROBES=2

FREEZE_PRETRAINED=1 # Keep the smoke run focused on newly initialized/adaptor parameters.
UNFREEZE_FIRST_N_BLOCKS=0
UNFREEZE_LAST_N_BLOCKS=0
UNFREEZE_TEXT_EMBEDDING=0
TRAIN_GPUS=1
TRAIN_STEPS=10
TRAIN_BATCH_SIZE=1
RESUME_CHECKPOINT=""
INIT_FROM_CHECKPOINT=""

# Edit resource values for your cluster. Some clusters use --gpus instead of --gres.
SLURM_PARTITION="" # Set this if PRAGYA requires an explicit partition.
SLURM_ACCOUNT="" # Optional account/project allocation.
CALIBRATION_TIME="24:00:00"
PREPARE_TIME="24:00:00"
CALIBRATION_CPUS=8
CALIBRATION_MEMORY="48G"
CALIBRATION_GPU_REQUEST="gpu:1"
TRAIN_TIME="48:00:00"
TRAIN_CPUS=8
TRAIN_MEMORY="96G"
TRAIN_GPU_REQUEST="gpu:${TRAIN_GPUS}"
# ------------------------------------------------------

for required in sbatch; do
  command -v "$required" >/dev/null || { echo "Missing command: $required" >&2; exit 1; }
done
[[ -d "$PROJECT_ROOT" ]] || { echo "PROJECT_ROOT does not exist: $PROJECT_ROOT" >&2; exit 1; }
[[ -f "$MANIFEST" ]] || { echo "Manifest does not exist: $MANIFEST" >&2; exit 1; }
[[ -f "$BASE_CONFIG" ]] || { echo "Config does not exist: $BASE_CONFIG" >&2; exit 1; }
[[ -x "$PYTHON" ]] || { echo "Python executable is not executable: $PYTHON" >&2; exit 1; }

RUN_ROOT="$(mkdir -p "$RUN_ROOT" && cd "$RUN_ROOT" && pwd)"
RUN_CONFIG="$RUN_ROOT/config_hpc.yaml"
CACHE_DIR="$RUN_ROOT/cache"
CALIBRATION_DIR="$RUN_ROOT/calibration"
OUTPUT_DIR="$RUN_ROOT/checkpoints"
mkdir -p "$CACHE_DIR" "$CALIBRATION_DIR" "$OUTPUT_DIR" "$RUN_ROOT/logs"

export PROJECT_ROOT PYTHON ENV_ACTIVATE MANIFEST RUN_CONFIG CACHE_DIR HF_HOME HF_DATASETS_CACHE
export CALIBRATION_DIR OUTPUT_DIR EXTRA_LANGUAGES_CSV VOCAB_PATH TEXT_FRONTEND
export CALIBRATION_UTTERANCES JACOBIAN_UTTERANCES JACOBIAN_FRAMES CALIBRATION_PROBES
export FREEZE_PRETRAINED UNFREEZE_FIRST_N_BLOCKS UNFREEZE_LAST_N_BLOCKS
export UNFREEZE_TEXT_EMBEDDING TRAIN_GPUS TRAIN_STEPS RESUME_CHECKPOINT INIT_FROM_CHECKPOINT
export LORA_ENABLED LORA_RANK LORA_ALPHA
export TRAIN_BATCH_SIZE

if [[ "$SMOKE_TEST" == "1" ]]; then
  CALIBRATION_UTTERANCES=8
  JACOBIAN_UTTERANCES=2
  JACOBIAN_FRAMES=8
  CALIBRATION_PROBES=2
  TRAIN_STEPS=10
  TRAIN_BATCH_SIZE=1
  CALIBRATION_TIME="00:08:00"
  PREPARE_TIME="00:12:00"
  TRAIN_TIME="00:10:00"
  CALIBRATION_MEMORY="24G"
  TRAIN_MEMORY="48G"
  TRAIN_GPUS=1
  TRAIN_GPU_REQUEST="gpu:1"
fi
export CALIBRATION_UTTERANCES JACOBIAN_UTTERANCES JACOBIAN_FRAMES CALIBRATION_PROBES
export TRAIN_STEPS TRAIN_GPUS TRAIN_TIME TRAIN_MEMORY TRAIN_GPU_REQUEST
export CALIBRATION_TIME CALIBRATION_MEMORY CALIBRATION_GPU_REQUEST PREPARE_TIME

"$PYTHON" - "$BASE_CONFIG" "$RUN_CONFIG" <<'PY'
import os
import sys
from pathlib import Path
import yaml

base_path, output_path = map(Path, sys.argv[1:])
config = yaml.safe_load(base_path.read_text(encoding="utf-8"))
model = config.setdefault("model", {})
train = config.setdefault("train", {})

languages = list(model.get("languages") or [])
extra = [item.strip() for item in os.environ.get("EXTRA_LANGUAGES_CSV", "").split(",") if item.strip()]
model["languages"] = list(dict.fromkeys([*languages, *extra]))
vocab_path = os.environ.get("VOCAB_PATH", "").strip()
if vocab_path:
    model["vocab_path"] = vocab_path

train["freeze_pretrained"] = os.environ.get("FREEZE_PRETRAINED", "1") == "1"
train["ipa_backend"] = os.environ.get("TEXT_FRONTEND", "phonemizer")
train["unfreeze_first_n_blocks"] = int(os.environ.get("UNFREEZE_FIRST_N_BLOCKS", "0"))
train["unfreeze_last_n_blocks"] = int(os.environ.get("UNFREEZE_LAST_N_BLOCKS", "0"))
train["unfreeze_text_embedding"] = os.environ.get("UNFREEZE_TEXT_EMBEDDING", "0") == "1"
train["unfreeze_first_last_blocks"] = False
train["lora_enabled"] = os.environ.get("LORA_ENABLED", "1") == "1"
train["lora_rank"] = int(os.environ.get("LORA_RANK", "8"))
train["lora_alpha"] = float(os.environ.get("LORA_ALPHA", "16"))
train["batch_size"] = int(os.environ.get("TRAIN_BATCH_SIZE", "2"))

output_path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
print(f"Wrote run config: {output_path}")
print(f"Languages ({len(model['languages'])}): {', '.join(model['languages'])}")
print("Freeze transferred backbone:", train["freeze_pretrained"])
print("DiT LoRA:", train["lora_enabled"], "rank", train["lora_rank"], "alpha", train["lora_alpha"])
print("Trainable boundary blocks:", train["unfreeze_first_n_blocks"], "first,", train["unfreeze_last_n_blocks"], "last")
PY

sbatch_args=(--parsable --cpus-per-task="$CALIBRATION_CPUS" --mem="$CALIBRATION_MEMORY"
  --time="$CALIBRATION_TIME" --gres="$CALIBRATION_GPU_REQUEST"
  --output="$RUN_ROOT/logs/calibration-%j.out" --error="$RUN_ROOT/logs/calibration-%j.err")
if [[ -n "$SLURM_PARTITION" ]]; then sbatch_args+=(--partition="$SLURM_PARTITION"); fi
if [[ -n "$SLURM_ACCOUNT" ]]; then sbatch_args+=(--account="$SLURM_ACCOUNT"); fi
calibration_job_id="$(sbatch "${sbatch_args[@]}" --export=ALL "$PROJECT_ROOT/scripts/hpc/calibration_job.sh")"
calibration_job_id="${calibration_job_id%%;*}"

prepare_args=(--parsable --cpus-per-task="$CALIBRATION_CPUS" --mem="$CALIBRATION_MEMORY"
  --time="$PREPARE_TIME" --gres="$CALIBRATION_GPU_REQUEST"
  --dependency="afterok:$calibration_job_id"
  --output="$RUN_ROOT/logs/prepare-%j.out" --error="$RUN_ROOT/logs/prepare-%j.err")
if [[ -n "$SLURM_PARTITION" ]]; then prepare_args+=(--partition="$SLURM_PARTITION"); fi
if [[ -n "$SLURM_ACCOUNT" ]]; then prepare_args+=(--account="$SLURM_ACCOUNT"); fi
prepare_job_id="$(sbatch "${prepare_args[@]}" --export=ALL "$PROJECT_ROOT/scripts/hpc/prepare_job.sh")"
prepare_job_id="${prepare_job_id%%;*}"

train_args=(--parsable --cpus-per-task="$TRAIN_CPUS" --mem="$TRAIN_MEMORY"
  --time="$TRAIN_TIME" --gres="$TRAIN_GPU_REQUEST"
  --dependency="afterok:$prepare_job_id"
  --output="$RUN_ROOT/logs/training-%j.out" --error="$RUN_ROOT/logs/training-%j.err")
if [[ -n "$SLURM_PARTITION" ]]; then train_args+=(--partition="$SLURM_PARTITION"); fi
if [[ -n "$SLURM_ACCOUNT" ]]; then train_args+=(--account="$SLURM_ACCOUNT"); fi
training_job_id="$(sbatch "${train_args[@]}" --export=ALL "$PROJECT_ROOT/scripts/hpc/training_job.sh")"
training_job_id="${training_job_id%%;*}"

echo "Submitted calibration job: $calibration_job_id"
echo "Submitted cache job:       $prepare_job_id (starts after calibration succeeds)"
echo "Submitted training job:    $training_job_id (starts after cache preparation succeeds)"
echo "Run directory:             $RUN_ROOT"
