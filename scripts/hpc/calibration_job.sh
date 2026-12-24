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
: "${CALIBRATION_DIR:?Set CALIBRATION_DIR in submit_slurm.sh}"

if [[ -n "${ENV_ACTIVATE:-}" ]]; then
  # shellcheck source=/dev/null
  source "$ENV_ACTIVATE"
fi

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

calibration_args=(
  --manifest "$MANIFEST"
  --output "$CALIBRATION_DIR"
  --config "$RUN_CONFIG"
  --device cuda
  --jacobian-utterances "${JACOBIAN_UTTERANCES:-64}"
  --jacobian-frames "${JACOBIAN_FRAMES:-32}"
)
if [[ "${CALIBRATION_UTTERANCES:-0}" != "0" ]]; then
  calibration_args+=(--max-utterances "$CALIBRATION_UTTERANCES")
fi
if [[ -n "${CALIBRATION_PROBES:-}" ]]; then
  calibration_args+=(--probes "$CALIBRATION_PROBES")
fi

"$PYTHON" scripts/calibrate_hcfm.py "${calibration_args[@]}"
test -s "$CALIBRATION_DIR/calibration.pt"
echo "Calibration job complete: $CALIBRATION_DIR/calibration.pt"
