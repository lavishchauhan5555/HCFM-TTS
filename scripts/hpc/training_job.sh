#!/usr/bin/env bash
set -euo pipefail

if [[ -n "${RUN_ENV_FILE:-}" ]]; then
  [[ -f "$RUN_ENV_FILE" ]] || { echo "Run environment file not found: $RUN_ENV_FILE" >&2; exit 1; }
  # shellcheck source=/dev/null
  source "$RUN_ENV_FILE"
fi

: "${PROJECT_ROOT:?Set PROJECT_ROOT in submit_slurm.sh}"
: "${PYTHON:?Set PYTHON in submit_slurm.sh}"
: "${MANIFEST:?Set MANIFEST in submit_slurm.sh}"
: "${RUN_CONFIG:?Set RUN_CONFIG in submit_slurm.sh}"
: "${CACHE_DIR:?Set CACHE_DIR in submit_slurm.sh}"
: "${CALIBRATION_DIR:?Set CALIBRATION_DIR in submit_slurm.sh}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR in submit_slurm.sh}"
: "${TRAIN_GPUS:?Set TRAIN_GPUS in submit_slurm.sh}"

if [[ -n "${ENV_ACTIVATE:-}" ]]; then
  # shellcheck source=/dev/null
  source "$ENV_ACTIVATE"
fi

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
test -s "$CALIBRATION_DIR/calibration.pt"
mkdir -p "$OUTPUT_DIR"
"$PYTHON" -c 'import torch,sys; n=torch.cuda.device_count(); expected=int(sys.argv[1]); print(f"Visible CUDA devices: {n}"); sys.exit(0 if n == expected else 1)' "$TRAIN_GPUS" || {
  echo "Allocated CUDA GPU count does not match TRAIN_GPUS=$TRAIN_GPUS" >&2
  exit 1
}

train_args=(
  --manifest "$MANIFEST"
  --cache "$CACHE_DIR"
  --calibration "$CALIBRATION_DIR/calibration.pt"
  --output "$OUTPUT_DIR"
  --steps "${TRAIN_STEPS:-50000}"
  --config "$RUN_CONFIG"
  --device cuda
)
if [[ "${FREEZE_PRETRAINED:-1}" == "1" ]]; then
  train_args+=(--freeze-pretrained)
else
  train_args+=(--unfreeze-pretrained)
fi
if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then
  train_args+=(--resume "$RESUME_CHECKPOINT")
elif [[ -n "${INIT_FROM_CHECKPOINT:-}" ]]; then
  train_args+=(--init-from "$INIT_FROM_CHECKPOINT")
fi

echo "Launching single-node DDP with $TRAIN_GPUS GPU processes"
"$PYTHON" -m torch.distributed.run \
  --standalone \
  --nnodes=1 \
  --nproc_per_node="$TRAIN_GPUS" \
  "$PROJECT_ROOT/scripts/hpc/cli_entrypoint.py" train \
  "${train_args[@]}"
