#!/usr/bin/env bash
set -euo pipefail

: "${PROJECT_ROOT:?Set PROJECT_ROOT in submit_slurm.sh}"
: "${PYTHON:?Set PYTHON in submit_slurm.sh}"
: "${MANIFEST:?Set MANIFEST in submit_slurm.sh}"
: "${RUN_CONFIG:?Set RUN_CONFIG in submit_slurm.sh}"
: "${CACHE_DIR:?Set CACHE_DIR in submit_slurm.sh}"
: "${CALIBRATION_DIR:?Set CALIBRATION_DIR in submit_slurm.sh}"

if [[ -n "${ENV_ACTIVATE:-}" ]]; then
  # shellcheck source=/dev/null
  source "$ENV_ACTIVATE"
fi

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

echo "Preparing or completing cached Mimi features in: $CACHE_DIR"
"$PYTHON" scripts/hpc/cli_entrypoint.py prepare \
  --manifest "$MANIFEST" \
  --output "$CACHE_DIR" \
  --config "$RUN_CONFIG" \
  --device cuda

"$PYTHON" - "$MANIFEST" "$CACHE_DIR" <<'PY'
import csv
import sys
from pathlib import Path

manifest = Path(sys.argv[1])
cache = Path(sys.argv[2])
with manifest.open(newline="", encoding="utf-8-sig") as stream:
    rows = list(csv.DictReader(stream))
missing = [i for i in range(len(rows)) if not (cache / f"{i:09d}.pt").is_file()]
if missing:
    raise SystemExit(f"Feature preparation incomplete: {len(missing)} cache files missing; first index {missing[0]}.")
print(f"Feature cache ready: {len(rows)} rows")
PY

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
