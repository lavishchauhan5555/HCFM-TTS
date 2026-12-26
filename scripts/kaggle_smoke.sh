#!/usr/bin/env bash
set -euo pipefail

# Kaggle Notebook: enable GPU, clone the repo to /kaggle/working/HCFM-TTS,
# then run: bash scripts/kaggle_smoke.sh
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
DATA_DIR="${DATA_DIR:-$PROJECT_ROOT/data/english_librispeech_3h}"
RUN_DIR="${RUN_DIR:-/kaggle/working/hcfm_t4_smoke}"
MANIFEST="$DATA_DIR/train_manifest.csv"
CONFIG="$RUN_DIR/config_t4.yaml"
CALIBRATION="$RUN_DIR/calibration"
CACHE="$RUN_DIR/cache"
CHECKPOINTS="$RUN_DIR/checkpoints"
TARGET_HOURS="${TARGET_HOURS:-3}"
TRAIN_GPUS="${TRAIN_GPUS:-2}"
TRAIN_STEPS="${TRAIN_STEPS:-20}"

cd "$PROJECT_ROOT"
mkdir -p "$RUN_DIR" "$CHECKPOINTS"

# Kaggle commonly has PyTorch and CUDA preinstalled. Install only the small
# data/export dependencies and expose this checkout's package without resolving
# or replacing Kaggle's CUDA-specific PyTorch installation.
"$PYTHON" -m pip install -q datasets soundfile
"$PYTHON" -m pip install -q -e .

# Editable installation may resolve a newer torchaudio than Kaggle's existing
# CUDA PyTorch. Reinstall the torchaudio wheel matching the installed torch.
TORCH_VERSION="$("$PYTHON" -c 'import torch; print(torch.__version__.split("+", 1)[0])')"
TORCH_INDEX="$("$PYTHON" -c 'import torch; cuda=torch.version.cuda; print("https://download.pytorch.org/whl/" + ("cu" + cuda.replace(".", "") if cuda else "cpu"))')"
echo "Matching torchaudio $TORCH_VERSION to $("$PYTHON" -c 'import torch; print(torch.__version__)') from $TORCH_INDEX"
"$PYTHON" -m pip install -q --force-reinstall --no-deps \
  --index-url "$TORCH_INDEX" "torchaudio==$TORCH_VERSION"
"$PYTHON" -c 'import torch, torchaudio; print("Torch/Torchaudio:", torch.__version__, torchaudio.__version__); assert torch.__version__.split("+", 1)[0] == torchaudio.__version__.split("+", 1)[0], "Torch and torchaudio versions do not match"'

if [[ ! -s "$MANIFEST" || ! -s "$DATA_DIR/SOURCE.txt" ]]; then
  "$PYTHON" data/prepare_english_dataset.py \
    --output "$DATA_DIR" \
    --target-hours "$TARGET_HOURS"
fi

"$PYTHON" - "$PROJECT_ROOT/config.yaml" "$CONFIG" <<'PY'
import sys
from pathlib import Path
import yaml
source, target = map(Path, sys.argv[1:])
config = yaml.safe_load(source.read_text(encoding="utf-8"))
config.setdefault("train", {})["mixed_precision"] = "fp16"  # T4-compatible AMP
config["train"]["batch_size"] = 1
config["train"]["freeze_pretrained"] = True
config["train"]["warmup_steps"] = 2
config["train"]["log_every"] = 1
config["train"]["save_every"] = 10
config["train"]["num_workers"] = 2
config["train"]["lora_enabled"] = True
config["train"]["lora_rank"] = 8
config["train"]["lora_alpha"] = 16
vocab_path = (source.parent / "src" / "vocab_full_ipa.txt").resolve()
if not vocab_path.is_file():
    raise FileNotFoundError(f"Project vocabulary file not found: {vocab_path}")
config["model"]["vocab_path"] = str(vocab_path)
# LibriSpeech transcripts are plain English; avoid a runtime eSpeak dependency.
config["train"]["ipa_backend"] = "grapheme"
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
print(f"Using custom vocabulary: {vocab_path}")
print(f"Wrote T4 run config: {target}")
PY

TRAIN_GPUS="$TRAIN_GPUS" "$PYTHON" -c 'import os, torch; expected=int(os.environ["TRAIN_GPUS"]); print("PyTorch:", torch.__version__); print("CUDA:", torch.cuda.is_available()); print("Visible GPUs:", torch.cuda.device_count()); [print(f"GPU {i}: {torch.cuda.get_device_name(i)}") for i in range(torch.cuda.device_count())]; assert torch.cuda.is_available(), "Enable a Kaggle GPU accelerator first"; assert torch.cuda.device_count() >= expected, f"Need {expected} visible GPUs"'

"$PYTHON" scripts/calibrate_hcfm.py \
  --manifest "$MANIFEST" \
  --output "$CALIBRATION" \
  --config "$CONFIG" \
  --device cuda \
  --max-utterances 24 \
  --jacobian-utterances 2 \
  --jacobian-frames 8 \
  --probes 2

"$PYTHON" -m hcfm_tts.cli prepare \
  --manifest "$MANIFEST" \
  --output "$CACHE" \
  --config "$CONFIG" \
  --device cuda

"$PYTHON" -m torch.distributed.run \
  --standalone --nnodes=1 --nproc_per_node="$TRAIN_GPUS" \
  -m hcfm_tts.cli train \
  --manifest "$MANIFEST" \
  --cache "$CACHE" \
  --calibration "$CALIBRATION/calibration.pt" \
  --output "$CHECKPOINTS" \
  --steps "$TRAIN_STEPS" \
  --config "$CONFIG" \
  --device cuda \
  --freeze-pretrained

echo "Smoke run complete. Checkpoints: $CHECKPOINTS"


