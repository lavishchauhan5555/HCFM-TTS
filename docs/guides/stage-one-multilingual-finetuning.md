# Stage 1 multilingual fine-tuning guide

This guide covers preparing a multilingual manifest, initializing Stage 1
from X-Voice, freezing the transferred backbone tensors, and the current
multi-GPU status.

## Important: distributed training is not implemented yet

The current `hcfm-train` loop is single-process. It does not initialize a
`torch.distributed` process group, wrap the model in DDP, use a
`DistributedSampler`, or restrict checkpoint/log writes to rank 0.
`accelerate` being an optional dependency does not enable distributed training
in this code.

**Do not launch this trainer with `torchrun`, `accelerate launch`, or multiple
independent processes sharing an output directory.** Each process would train
its own model and could overwrite the same checkpoints; gradients would not be
synchronized. The supported Stage 1 command below uses one GPU. The later
section lists the work required before a multi-GPU DDP launch command is safe.

## Stage 1 behavior

For a new Stage 1 run, the trainer downloads the configured X-Voice checkpoint
and transfers only tensors whose names and shapes match the HCFM DiT. With
`--freeze-pretrained`, it freezes the transferred parameter tensors only.
Newly initialized adapters and HCFM prediction heads remain trainable. The
transformer blocks are also put in evaluation mode while this freeze setting
is active.

The initial load report prints how many tensors were transferred and skipped.
Training stops if no tensors match. Use the same model dimensions as the
upstream checkpoint when maximum transfer is required.

## Build and audit the multilingual manifest

Use one CSV row per utterance. Required columns are `audio` and `text`;
`language` is optional in the reader but should be supplied for multilingual
training. `speaker_id` may be kept for dataset bookkeeping, but the current
dataset/trainer does not use it to choose a separate reference utterance.

```csv
audio,text,language,speaker_id
audio/en/001.wav,Hello there.,en,spk_001
audio/fr/002.wav,Bonjour.,fr,spk_002
audio/zh/003.wav,你好。,zh,spk_003
```

Rules to check before processing:

1. Split train/validation/test by speaker or recording source as appropriate;
   only the training manifest is used for feature preparation and calibration.
2. Resolve every relative audio path against the CSV's directory and verify
   each file can be decoded.
3. Use language codes listed in `model.languages` in `config.yaml`. Missing
   language values default to `en`; an unsupported explicit code raises an
   error during training.
4. The loader converts audio to mono and resamples it to 24 kHz. Keep text
   normalized and non-empty.
5. The current loader samples rows uniformly at random; it has no
   language-balanced sampler. Inspect per-language counts and durations. If
   balance is needed, create a documented balanced/oversampled training
   manifest while keeping validation data untouched.

The default config selects `ipa_backend: phonemizer`. Install the optional
phonemizer dependencies and the required eSpeak runtime for that environment,
and verify language support before a long run. For a pipeline smoke test,
`ipa_backend: grapheme` avoids phonemization but is not a substitute for
validating the intended multilingual text frontend.

## Prepare features and calibration once

Install the project in the environment where training will run (after
installing the matching PyTorch/CUDA build):

```powershell
pip install -e ".[train,phonemizer]"
```

Prepare cached Mimi features once; all training rows must have cached features
before `hcfm-train` starts:

```powershell
hcfm-prepare `
  --manifest data/train.csv `
  --output data/cache `
  --config config.yaml `
  --device cuda
```

Fit calibration on the same training split, as described in the
[pre-run calibration guide](pre-run-calibration.md):

```powershell
python scripts/calibrate_hcfm.py `
  --manifest data/train.csv `
  --output artifacts/calibration `
  --config config.yaml `
  --device cuda
```

The feature cache and calibration output are local artifacts, not source
files. They must be accessible to the training process. For a future
multi-node setup, place them on storage visible to every node and make them
read-only during training.

## Run Stage 1 on one GPU

```powershell
hcfm-train `
  --manifest data/train.csv `
  --cache data/cache `
  --calibration artifacts/calibration/calibration.pt `
  --output artifacts/stage1 `
  --steps 50000 `
  --freeze-pretrained `
  --config config.yaml `
  --device cuda
```

Batch size, gradient accumulation, optimizer settings, logging, and checkpoint
frequency come from `config.yaml`; they are not CLI overrides. The default
`batch_size` is 2 and `gradient_accumulation_steps` is 1. Reduce per-GPU batch
size if memory is insufficient, and use accumulation to increase the effective
batch while staying on one GPU.

The trainer writes `step_<n>.pt` and `latest.pt` under the output directory at
the configured save interval. Checkpoints contain model/optimizer/scheduler
state, scaler and RNG state, calibration, pretrained source/key metadata, and
the freeze setting.

To continue this same Stage 1 run, preserve the freeze mode and use `--resume`:

```powershell
hcfm-train `
  --manifest data/train.csv `
  --cache data/cache `
  --calibration artifacts/calibration/calibration.pt `
  --output artifacts/stage1 `
  --steps 50000 `
  --freeze-pretrained `
  --resume artifacts/stage1/latest.pt `
  --config config.yaml `
  --device cuda
```

`--steps` is the desired total step number, not the number of additional
steps. To begin Stage 2 later, use `--init-from` with the Stage 1 checkpoint
and `--unfreeze-pretrained`; Stage 2 intentionally starts a fresh optimizer
and scheduler.

## Checks before a long run

- Run a short smoke training job and confirm the X-Voice load count is
  non-zero, a loss is logged, and a checkpoint is written and reloads.
- Check the manifest language distribution and listen to/review representative
  data from every language.
- Confirm cached file count matches manifest rows. The cache uses row indices,
  so do not reorder or edit the manifest after preparation without rebuilding
  the cache.
- Record the config, manifest version, calibration metadata, checkpoint
  revision, and per-language data counts with each experiment.
- The current training prompt is a random prefix of the same utterance, not an
  independent reference recording. `speaker_id` is not yet a conditioning
  input; do not interpret this scaffold as a validated multi-speaker setup.

## Requirements before enabling multi-GPU DDP

These are implementation requirements, not commands supported by the current
trainer:

1. Initialize a process group, select `LOCAL_RANK`'s CUDA device, and make all
   ranks agree on configuration, calibration, and checkpoint state.
2. Apply pretrained loading and the Stage 1 freeze policy consistently, then
   wrap the trainable model in `DistributedDataParallel`.
3. Replace ordinary shuffle with `DistributedSampler`; call `set_epoch()` for
   each epoch/iterator cycle so ranks receive coordinated, changing samples.
4. Ensure every rank executes the same optimizer-step count, gradient
   accumulation, and failure/exit path. Seed ranks and data workers
   deterministically without making every rank consume identical batches.
5. Restrict logs and checkpoint writes to rank 0; save the underlying model
   state correctly and preserve optimizer, scheduler, scaler, and per-rank RNG
   state for resume.
6. Reduce logged losses across ranks and verify the effective global batch:
   `per_rank_batch × world_size × gradient_accumulation_steps`.
7. Test a one-GPU run against a two-GPU run for synchronized parameters,
   distinct data shards, no checkpoint races, and successful resume before
   using multi-node training.

Until those checks pass in code, use the single-GPU command above. Gradient
accumulation increases effective batch size but does not provide multi-GPU
throughput.
