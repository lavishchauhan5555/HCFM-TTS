# Pre-run calibration guide

This guide explains how to compute and reuse the Mimi acoustic-latent mean,
ZCA whitening transform, covariance, and decoder-Jacobian channel weights
before HCFM training.

## What this implementation calibrates

Mimi codebook 0 is treated as the semantic stream. Calibration is fit on the
sum of the two acoustic residual groups produced from codebooks 1-7:

```text
acoustic = tier_2 + tier_3
```

For all acoustic frames in the selected calibration manifest, the code
computes a float64 streaming mean and sample covariance. It regularizes the
covariance with `flow.whitening_epsilon` and forms a symmetric ZCA transform.
For row-vector latents, the transforms are:

```text
whiten(x)   = (x - mean) @ whitening
unwhiten(x) = x @ dewhitening + mean
```

The Jacobian term estimates the diagonal of `J.T @ J` with Rademacher
Hutchinson probes. Here, `J` maps a whitened acoustic latent through the
frozen Mimi decoder to waveform samples while the semantic latent is held
fixed. The estimated channel sensitivities are normalized to mean 1 and
clamped to at least `1e-4`. Training anneals this metric toward identity as
flow time approaches 1.

## Inputs and dataset rules

Use the **training split only**. Do not include validation or test audio when
fitting calibration; those sets should remain independent for evaluation.
Prefer a calibration subset whose languages, speakers, durations, and
recording conditions resemble the training distribution.

The manifest is a UTF-8 CSV with at least:

```csv
audio,text,language
audio/en/sample_001.wav,Example sentence.,en
audio/fr/sample_002.wav,Une phrase exemple.,fr
```

Audio paths may be absolute or relative to the manifest. The loader converts
audio to mono and resamples it to 24 kHz. Calibration reads raw audio; it does
not require the prepared feature cache. The manifest's `language` column is
not used to calculate the codec statistics, but retain it for the later
training stage. Calibration uses a fixed random seed to choose its Jacobian
examples; it does not perform language-stratified sampling automatically.

## Run calibration

Run from the project root in the configured Python environment. The project
recommends Linux/WSL2 for the Moshi/Mimi CUDA stack. Calibration currently
runs as one process on one selected device; it is not distributed across GPUs.
Run it once, then use the saved `calibration.pt` in single-GPU or DDP training.

```powershell
python scripts/calibrate_hcfm.py `
  --manifest data/train.csv `
  --output artifacts/calibration `
  --config config.yaml `
  --device cuda
```

The script loads Mimi from the repository configured at
`codec.hf_repo`. Defaults are:

| Option | Default | Meaning |
| --- | ---: | --- |
| `--max-utterances` | all | Optional cap on randomly ordered manifest rows used for ZCA and Jacobian sampling. |
| `--jacobian-utterances` | 64 | Maximum number of eligible utterances used for Jacobian estimation. |
| `--jacobian-frames` | 32 | Leading frames taken from each eligible utterance. |
| `--probes` | `flow.jacobian_probes` (16) | Rademacher probes per Jacobian batch. |
| `flow.jacobian_batch_size` | 4 | Number of utterances decoded together for Jacobian estimation. |
| `flow.whitening_epsilon` | `1e-5` | Covariance regularization before eigendecomposition. |

An utterance shorter than `--jacobian-frames` still contributes all its frames
to the mean/covariance, but is not eligible for Jacobian estimation. The run
fails if it finds no eligible utterance.

For a smoke test, use a small cap, fewer Jacobian examples/frames, and fewer
probes; do not use smoke-test artifacts for a final training run:

```powershell
python scripts/calibrate_hcfm.py `
  --manifest data/train.csv `
  --output artifacts/calibration-smoke `
  --config config.yaml `
  --device cuda `
  --max-utterances 8 `
  --jacobian-utterances 4 `
  --jacobian-frames 8 `
  --probes 2
```

## Outputs and handoff to training

The output directory contains:

| File | Contents |
| --- | --- |
| `calibration.pt` | All tensors consumed by training: mean, whitening, dewhitening, Jacobian weight, and regularized covariance. |
| `mean.pt` | Acoustic residual mean. |
| `covariance.pt` | Regularized acoustic residual covariance. |
| `jacobian_weight.pt` | Normalized decoder-sensitivity channel weights. |
| `calibration_metadata.json` | Manifest/config paths, codec, frame and utterance counts, probe settings, epsilon, and seed. |

Pass the combined calibration file to training:

```powershell
hcfm-train `
  --manifest data/train.csv `
  --cache data/cache `
  --calibration artifacts/calibration/calibration.pt `
  --output artifacts/stage1 `
  --steps 50000 `
  --freeze-pretrained `
  --device cuda
```

Keep the calibration file unchanged through both fine-tuning stages and use
the same file for evaluation/inference from that run. Recompute it if the Mimi
codec/checkpoint, codebook grouping, training corpus, or acoustic preprocessing
changes. Checkpoints also store the calibration tensors used for training.

## Validation and troubleshooting

- Confirm `calibration.pt` and `calibration_metadata.json` were created and
  that `latent_frames` is comfortably larger than the latent dimension. A very
  small sample can produce an unstable covariance even though the code can
  calculate it.
- If the run reports that no utterance is long enough, lower
  `--jacobian-frames` for a diagnostic run or provide longer examples. Do not
  silently skip Jacobian calibration for the final run.
- If Jacobian estimation exhausts GPU memory, lower `flow.jacobian_batch_size`
  and/or the probe/utterance/frame counts. Keep at least the configured final
  probe count for the production artifact.
- If CUDA is unavailable, choose `--device cpu`; this is correct but can be
  substantially slower.
- Treat the metadata as part of the artifact. It records the sample selection
  settings needed to reproduce the calibration.
