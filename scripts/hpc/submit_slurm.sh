#!/usr/bin/env bash
set -euo pipefail

# ---------- Edit these paths and run settings ----------
PROJECT_ROOT="/shared/path/to/HCFM-TTS"
PYTHON="/shared/path/to/venv/bin/python"
ENV_ACTIVATE="" # Optional: /shared/path/to/venv/bin/activate
MANIFEST="/shared/data/train_manifest.csv"
BASE_CONFIG="$PROJECT_ROOT/config.yaml"
RUN_ROOT="/shared/experiments/hcfm_multilingual_run1"

# Comma-separated language IDs to add to config.yaml's existing model.languages.
EXTRA_LANGUAGES_CSV="ck,gr,ng"
VOCAB_PATH="" # Optional override; blank preserves model.vocab_path from BASE_CONFIG.
TEXT_FRONTEND="phonemizer" # phonemizer or grapheme; must match how the vocabulary was built.

# Calibration uses all manifest rows when this is 0; otherwise it samples this many.
CALIBRATION_UTTERANCES=0
JACOBIAN_UTTERANCES=64
JACOBIAN_FRAMES=32
CALIBRATION_PROBES="" # Empty uses flow.jacobian_probes from the config.

FREEZE_PRETRAINED=1
UNFREEZE_FIRST_N_BLOCKS=0
UNFREEZE_LAST_N_BLOCKS=2
UNFREEZE_TEXT_EMBEDDING=1
TRAIN_GPUS=4
TRAIN_STEPS=50000
RESUME_CHECKPOINT=""
INIT_FROM_CHECKPOINT=""

# Edit resource values for your cluster. Some clusters use --gpus instead of --gres.
SLURM_PARTITION="gpu"
SLURM_ACCOUNT="" # Optional account/project allocation.
CALIBRATION_TIME="24:00:00"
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

export PROJECT_ROOT PYTHON ENV_ACTIVATE MANIFEST RUN_CONFIG CACHE_DIR
export CALIBRATION_DIR OUTPUT_DIR EXTRA_LANGUAGES_CSV VOCAB_PATH TEXT_FRONTEND
export CALIBRATION_UTTERANCES JACOBIAN_UTTERANCES JACOBIAN_FRAMES CALIBRATION_PROBES
export FREEZE_PRETRAINED UNFREEZE_FIRST_N_BLOCKS UNFREEZE_LAST_N_BLOCKS
export UNFREEZE_TEXT_EMBEDDING TRAIN_GPUS TRAIN_STEPS RESUME_CHECKPOINT INIT_FROM_CHECKPOINT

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

output_path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
print(f"Wrote run config: {output_path}")
print(f"Languages ({len(model['languages'])}): {', '.join(model['languages'])}")
print("Freeze transferred backbone:", train["freeze_pretrained"])
print("Trainable boundary blocks:", train["unfreeze_first_n_blocks"], "first,", train["unfreeze_last_n_blocks"], "last")
PY

sbatch_args=(--parsable --cpus-per-task="$CALIBRATION_CPUS" --mem="$CALIBRATION_MEMORY"
  --time="$CALIBRATION_TIME" --gres="$CALIBRATION_GPU_REQUEST"
  --output="$RUN_ROOT/logs/calibration-%j.out" --error="$RUN_ROOT/logs/calibration-%j.err")
if [[ -n "$SLURM_PARTITION" ]]; then sbatch_args+=(--partition="$SLURM_PARTITION"); fi
if [[ -n "$SLURM_ACCOUNT" ]]; then sbatch_args+=(--account="$SLURM_ACCOUNT"); fi
calibration_job_id="$(sbatch "${sbatch_args[@]}" --export=ALL "$PROJECT_ROOT/scripts/hpc/calibration_job.sh")"
calibration_job_id="${calibration_job_id%%;*}"

train_args=(--parsable --cpus-per-task="$TRAIN_CPUS" --mem="$TRAIN_MEMORY"
  --time="$TRAIN_TIME" --gres="$TRAIN_GPU_REQUEST"
  --dependency="afterok:$calibration_job_id"
  --output="$RUN_ROOT/logs/training-%j.out" --error="$RUN_ROOT/logs/training-%j.err")
if [[ -n "$SLURM_PARTITION" ]]; then train_args+=(--partition="$SLURM_PARTITION"); fi
if [[ -n "$SLURM_ACCOUNT" ]]; then train_args+=(--account="$SLURM_ACCOUNT"); fi
training_job_id="$(sbatch "${train_args[@]}" --export=ALL "$PROJECT_ROOT/scripts/hpc/training_job.sh")"
training_job_id="${training_job_id%%;*}"

echo "Submitted calibration job: $calibration_job_id"
echo "Submitted training job:    $training_job_id (starts after calibration succeeds)"
echo "Run directory:             $RUN_ROOT"
