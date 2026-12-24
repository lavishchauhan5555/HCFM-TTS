#!/usr/bin/env bash
set -euo pipefail

# PBS/PARAM Pragya launcher. Edit the paths, project, and queue before use.
SMOKE_TEST=0
PROJECT_ROOT="/home/ee/visitor/lavishch.visitor/HCFM-TTS"
PYTHON="/home/ee/visitor/lavishch.visitor/venvs/hcfm/bin/python"
ENV_ACTIVATE="" # Optional script that loads cluster modules and activates the venv.
MANIFEST="/home/ee/visitor/lavishch.visitor/scratch/datasets/librispeech-smoke/train_manifest.csv"
BASE_CONFIG="$PROJECT_ROOT/config.yaml"
RUN_ROOT="/home/ee/visitor/lavishch.visitor/scratch/runs/hcfm_librispeech_smoke"
HF_HOME="/home/ee/visitor/lavishch.visitor/scratch/hf_cache"
HF_DATASETS_CACHE="$HF_HOME/datasets"
PBS_PROJECT="ee" # IITD project code usually matches the /home/<project>/ path segment; verify with HPC docs.
PBS_QUEUE="standard"

EXTRA_LANGUAGES_CSV=""
VOCAB_PATH=""
TEXT_FRONTEND="grapheme"
LORA_ENABLED=1
LORA_RANK=8
LORA_ALPHA=16
FREEZE_PRETRAINED=1
TRAIN_GPUS=1
TRAIN_STEPS=10
TRAIN_BATCH_SIZE=1
CALIBRATION_UTTERANCES=8
JACOBIAN_UTTERANCES=2
JACOBIAN_FRAMES=8
CALIBRATION_PROBES=2
RESUME_CHECKPOINT=""
INIT_FROM_CHECKPOINT=""

CALIBRATION_TIME="24:00:00"
PREPARE_TIME="24:00:00"
TRAIN_TIME="48:00:00"
CALIBRATION_CPUS=8
TRAIN_CPUS=8
CALIBRATION_MEMORY="48gb"
TRAIN_MEMORY="96gb"

for required in qsub; do
  command -v "$required" >/dev/null || { echo "Missing command: $required" >&2; exit 1; }
done
[[ -d "$PROJECT_ROOT" ]] || { echo "PROJECT_ROOT does not exist: $PROJECT_ROOT" >&2; exit 1; }
[[ -f "$MANIFEST" ]] || { echo "Manifest does not exist: $MANIFEST" >&2; exit 1; }
[[ -f "$BASE_CONFIG" ]] || { echo "Config does not exist: $BASE_CONFIG" >&2; exit 1; }
[[ -x "$PYTHON" ]] || { echo "Python executable is not executable: $PYTHON" >&2; exit 1; }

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
  CALIBRATION_MEMORY="24gb"
  TRAIN_MEMORY="48gb"
fi
export PROJECT_ROOT PYTHON ENV_ACTIVATE MANIFEST EXTRA_LANGUAGES_CSV VOCAB_PATH TEXT_FRONTEND HF_HOME HF_DATASETS_CACHE
export LORA_ENABLED LORA_RANK LORA_ALPHA FREEZE_PRETRAINED TRAIN_GPUS TRAIN_STEPS TRAIN_BATCH_SIZE
export CALIBRATION_UTTERANCES JACOBIAN_UTTERANCES JACOBIAN_FRAMES CALIBRATION_PROBES
export RESUME_CHECKPOINT INIT_FROM_CHECKPOINT

RUN_ROOT="$(mkdir -p "$RUN_ROOT" && cd "$RUN_ROOT" && pwd)"
RUN_CONFIG="$RUN_ROOT/config_hpc.yaml"
RUN_ENV_FILE="$RUN_ROOT/run_env.sh"
CACHE_DIR="$RUN_ROOT/cache"
CALIBRATION_DIR="$RUN_ROOT/calibration"
OUTPUT_DIR="$RUN_ROOT/checkpoints"
mkdir -p "$CACHE_DIR" "$CALIBRATION_DIR" "$OUTPUT_DIR" "$RUN_ROOT/logs"
export RUN_ROOT RUN_CONFIG CACHE_DIR CALIBRATION_DIR OUTPUT_DIR

if [[ -n "$ENV_ACTIVATE" ]]; then
  # shellcheck source=/dev/null
  source "$ENV_ACTIVATE"
fi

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
train["freeze_pretrained"] = os.environ.get("FREEZE_PRETRAINED", "0") == "1"
train["ipa_backend"] = os.environ.get("TEXT_FRONTEND", "phonemizer")
train["lora_enabled"] = os.environ.get("LORA_ENABLED", "1") == "1"
train["lora_rank"] = int(os.environ.get("LORA_RANK", "8"))
train["lora_alpha"] = float(os.environ.get("LORA_ALPHA", "16"))
train["batch_size"] = int(os.environ.get("TRAIN_BATCH_SIZE", "2"))
output_path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
print(f"Wrote run config: {output_path}")
print(f"Languages ({len(model['languages'])}): {', '.join(model['languages'])}")
print(f"LoRA enabled: {train['lora_enabled']}; pretrained weights frozen: {train['freeze_pretrained']}")
PY

"$PYTHON" - "$RUN_ENV_FILE" <<'PY'
import os
import shlex
import sys
from pathlib import Path

keys = (
    "PROJECT_ROOT", "PYTHON", "ENV_ACTIVATE", "MANIFEST", "RUN_CONFIG", "RUN_ROOT",
    "HF_HOME", "HF_DATASETS_CACHE",
    "CACHE_DIR", "CALIBRATION_DIR", "OUTPUT_DIR", "EXTRA_LANGUAGES_CSV", "VOCAB_PATH",
    "TEXT_FRONTEND", "LORA_ENABLED", "LORA_RANK", "LORA_ALPHA", "FREEZE_PRETRAINED",
    "TRAIN_GPUS", "TRAIN_STEPS", "TRAIN_BATCH_SIZE", "CALIBRATION_UTTERANCES",
    "JACOBIAN_UTTERANCES", "JACOBIAN_FRAMES", "CALIBRATION_PROBES", "RESUME_CHECKPOINT",
    "INIT_FROM_CHECKPOINT",
)
Path(sys.argv[1]).write_text(
    "\n".join(f"export {key}={shlex.quote(os.environ[key])}" for key in keys) + "\n",
    encoding="utf-8",
)
PY

pbs_common=(-P "$PBS_PROJECT" -q "$PBS_QUEUE" -v "RUN_ENV_FILE=$RUN_ENV_FILE")
calibration_id="$(qsub "${pbs_common[@]}" -N hcfm_cal -l "select=1:ncpus=$CALIBRATION_CPUS:ngpus=1:mem=$CALIBRATION_MEMORY" -l "walltime=$CALIBRATION_TIME" -o "$RUN_ROOT/logs/calibration.out" -e "$RUN_ROOT/logs/calibration.err" "$PROJECT_ROOT/scripts/hpc/calibration_job.sh")"
prepare_id="$(qsub "${pbs_common[@]}" -N hcfm_cache -W "depend=afterok:$calibration_id" -l "select=1:ncpus=$CALIBRATION_CPUS:ngpus=1:mem=$CALIBRATION_MEMORY" -l "walltime=$PREPARE_TIME" -o "$RUN_ROOT/logs/prepare.out" -e "$RUN_ROOT/logs/prepare.err" "$PROJECT_ROOT/scripts/hpc/prepare_job.sh")"
training_id="$(qsub "${pbs_common[@]}" -N hcfm_train -W "depend=afterok:$prepare_id" -l "select=1:ncpus=$TRAIN_CPUS:ngpus=$TRAIN_GPUS:mem=$TRAIN_MEMORY" -l "walltime=$TRAIN_TIME" -o "$RUN_ROOT/logs/training.out" -e "$RUN_ROOT/logs/training.err" "$PROJECT_ROOT/scripts/hpc/training_job.sh")"

echo "Submitted calibration job: $calibration_id"
echo "Submitted cache job:       $prepare_id (after calibration succeeds)"
echo "Submitted training job:    $training_id (after cache succeeds)"
echo "Run directory:             $RUN_ROOT"
