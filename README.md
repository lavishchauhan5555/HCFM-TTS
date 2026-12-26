# HCFM-TTS

Research implementation scaffold for the architecture in the supplied monograph. It uses the official Moshi Mimi codec and adapts the X-Voice DiT implementation/checkpoint to Mimi latents. The first deliverable is a training and inference pipeline; trained HCFM weights are still required before meaningful speech generation.

The upstream X-Voice DiT implementation and its supporting modules are vendored under `src/x_voice/` (with trailing-whitespace-only normalization). HCFM-specific model code and the rest of the pipeline are organized under `src/hcfm_tts/`:

```text
src/
├── x_voice/model/             # upstream DiT and its support modules
└── hcfm_tts/
    ├── codec/                 # Mimi wrapper
    ├── data/                  # manifest, feature preparation, text frontend
    ├── inference/             # coupled semantic/acoustic sampling
    ├── models/                # HCFM heads and HF checkpoint transfer
    └── training/              # calibration, flow schedules, training loop
```

## Important model contract

Mimi is a discrete residual codec, not a drop-in continuous-latent codec with a published semantic/acoustic split matching the PDF's notation. Its official API exposes `encode()` as `[B, codebooks, frames]`, `decode_latent(codes)` for summing quantizer embeddings, and `encode_to_latent(..., quantize=False)` for the pre-quantizer encoder representation. This implementation treats codebook 0 as the semantic stream (consistent with Mimi's WavLM-distilled first codebook), and derives acoustic residual tiers from grouped later quantizer contributions. We do not whiten the pre-quantizer representation and then pretend it can be decoded from predicted states: predicted residuals live in the summed quantized-latent space consumed by Mimi's decoder.

X-Voice is an F5-TTS-derived mel-flow model. Its DiT transformer blocks are reusable, but the original input/output projections, text frontend, mel target, and vocoder contract are not. The adapter therefore builds the upstream `x_voice.model.backbones.dit.DiT` with Mimi's latent width and initializes only checkpoint tensors whose names and shapes match. Mismatched projections are newly initialized. This is transfer initialization, not zero-shot use of the X-Voice TTS checkpoint as an HCFM model. X-Voice weights are CC-BY-NC; review that license before commercial use.

## Setup

Use Python 3.11/3.12 and install a CUDA-matched PyTorch build first. The upstream Moshi documentation says its PyTorch stack is not officially supported on Windows and recommends substantial GPU memory; Linux/WSL2 is the practical training environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[train]"
```

The Python `phonemizer` package is installed with the project. The IPA
phonemizer also needs the native eSpeak NG library. On Debian or Ubuntu, install
it with `sudo apt-get install espeak-ng libespeak-ng1`. Installing these tools
does not provide a G2P voice for every language; check the backend's supported
language list before selecting IPA for a dataset. The Kaggle six-language smoke
script installs eSpeak NG automatically and reports unsupported language codes.

The X-Voice DiT source is bundled under `src/x_voice/model/backbones/dit.py` with its upstream modules. X-Voice checkpoint tensors are downloaded from Hugging Face at runtime by `hcfm_tts.models.pretrained`.

## End-to-end stages

1. Prepare a CSV with columns `audio,text,speaker_id,language`; paths may be relative to the CSV. Audio is resampled to 24 kHz and converted to Mimi codes and continuous quantizer contributions.
2. Fit offline latent ZCA statistics on the training set and estimate decoder-Jacobian channel weights.
3. Train the semantic mask-prediction and residual flow-matching heads jointly. Reference spans are kept as context; target frames receive independent tier schedules/noise. Checkpoints include configuration and calibration state.
4. Infer with text/audio conditioning, coupled semantic unmasking and acoustic Euler integration, then decode the predicted continuous latent through Mimi's native decoder.

```powershell
hcfm-prepare --manifest data/train.csv --output data/cache
hcfm-calibrate --manifest data/train.csv --output artifacts/calibration.pt
hcfm-train --manifest data/train.csv --calibration artifacts/calibration.pt --output artifacts/hcfm --steps 100000
hcfm-infer --checkpoint artifacts/hcfm/latest.pt --text "Hello there." --reference voice.wav --output generated.wav
```

### Two-stage fine-tuning

Stage 1 freezes only the parameter tensors that were actually loaded from the
X-Voice checkpoint. Newly initialized Mimi adapters and HCFM heads remain
trainable:

```powershell
hcfm-train --manifest data/train.csv --calibration artifacts/calibration.pt --output artifacts/stage1 --steps 50000 --freeze-pretrained
```

Stage 2 initializes from the Stage 1 model weights, unfreezes all parameters,
and creates a fresh optimizer and learning-rate schedule:

```powershell
hcfm-train --manifest data/train.csv --calibration artifacts/calibration.pt --output artifacts/stage2 --steps 50000 --init-from artifacts/stage1/latest.pt --unfreeze-pretrained
```

Use the same calibration file for both stages. `--init-from` intentionally
does not reuse optimizer state because Stage 1 and Stage 2 have different
trainable parameter sets. Use `--resume` to continue a checkpoint within the
same stage; its freeze setting must match the checkpoint.

To run calibration separately and persist mean, covariance, whitening matrices,
and decoder-Jacobian weights under a reusable directory:

```powershell
python scripts/calibrate_hcfm.py --manifest data/train.csv --output artifacts/calibration --device cuda
```

The output directory contains `calibration.pt`, `mean.pt`, `covariance.pt`,
`jacobian_weight.pt`, and `calibration_metadata.json`. `calibration.pt` is the
file consumed by training with `hcfm-train --calibration`.

## Practical guides

- [HPC smoke test guide](docs/guides/hpc-smoke-test.md): download LibriSpeech
  to HPC scratch and run the full Slurm pipeline.
- [Pre-run calibration guide](docs/guides/pre-run-calibration.md): fit reusable
  ZCA mean/covariance and decoder-Jacobian channel weights.
- [Stage 1 multilingual fine-tuning guide](docs/guides/stage-one-multilingual-finetuning.md):
  prepare a multilingual dataset, freeze transferred X-Voice weights, and
  run single-node distributed training with `torchrun`.
- [Colab calibration and training guide](docs/guides/colab-calibration-training.md):
  use the repository's calibration and training notebooks in Google Colab.

Calibration needs audio and the Mimi checkpoint. Training and inference load the X-Voice `ipa_v6` vocabulary from the same repository and pinned revision as the pretrained DiT. Text is normalized, optionally phonemized by eSpeak, split using `ipa_v6` token boundaries, then mapped to vocabulary IDs; out-of-vocabulary tokens emit a warning and use character fallback, with `<pad>` as the final fallback. Vocabulary IDs remain zero-based, and batch padding uses `-1` as expected by the DiT. The `grapheme` frontend setting skips phonemization but still uses the X-Voice vocabulary. Duration prediction remains a simple character-rate estimate, and the language-specific Chinese, Thai, Japanese, and Korean frontends from upstream X-Voice are not included.

## Configuration and limitations

Defaults match the X-Voice base DiT dimensions for maximum transformer-weight transfer and are therefore GPU-memory intensive. Reduce `model.dim/depth/heads` for a small experiment, understanding that fewer checkpoint tensors will match. The research claims in the PDF (quality, 4–12 step convergence, large speedups) are hypotheses; this repository does not claim them as validated results. Train/evaluate the ablation ladder in the PDF before drawing conclusions.
