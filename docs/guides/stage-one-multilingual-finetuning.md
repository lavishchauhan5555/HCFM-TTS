# Stage 1 multilingual fine-tuning guide

This guide covers preparing a multilingual manifest, initializing Stage 1
from X-Voice, freezing the transferred backbone tensors, and launching
single-node multi-GPU DistributedDataParallel (DDP) training.

## Distributed training support

The trainer supports single-node DDP when launched with `torchrun`. Each rank
uses its local CUDA device, the training manifest is sharded with
`DistributedSampler`, gradients are synchronized, loss denominators are
normalized across ranks, and only rank 0 writes checkpoints and logs. All
ranks must see the same manifest, feature cache, calibration file, config,
pretrained assets, and output directory.

Feature preparation (`hcfm-prepare`) and offline calibration
(`scripts/calibrate_hcfm.py`) remain single-process commands; they do not
become distributed just because training uses multiple GPUs. Run them once
before the DDP training launch. The examples target one Linux host with
CUDA/NCCL. Use `--init-from` rather than `--resume` when changing the number
of training processes.

## Stage 1 behavior

For a new Stage 1 run, the trainer downloads the configured X-Voice checkpoint
and transfers only tensors whose names and shapes match the HCFM DiT. With
`--freeze-pretrained`, it freezes the transferred parameter tensors only.
Newly initialized adapters and HCFM prediction heads remain trainable. The
transformer blocks are also put in evaluation mode while this freeze setting
is active. For partial fine-tuning, set `train.unfreeze_first_n_blocks` and
`train.unfreeze_last_n_blocks`; these count transformer blocks at the two ends
of the backbone. The default X-Voice backbone has 22 blocks. The older
`unfreeze_first_last_blocks` setting remains supported as an alias for one
trainable block at each end.

The initial load report prints how many tensors were transferred and skipped.
Training stops if no tensors match. Use the same model dimensions as the
upstream checkpoint when maximum transfer is required.

## Use a local text vocabulary

Set `model.vocab_path` to a UTF-8 file with one unique `ipa_v6` token per line.
The file must include `<pad>` and must not contain blank lines. Token IDs are
the zero-based line positions. Set `train.ipa_backend` to match the frontend
used to create the vocabulary. A local vocabulary remaps pretrained X-Voice
embedding rows by token string; newly added token rows keep their initialized
values and the text embedding remains trainable. The reserved filler embedding
row is preserved separately from vocabulary token rows.

`model.languages` is the ordered target language-ID list. Keep the original
X-Voice order in `model.xvoice_hf_languages`, then append new codes to
`model.languages`. The loader maps pretrained language embedding rows by code;
new language rows remain initialized and trainable. Language order must stay
fixed when resuming or running inference. New language IDs do not add
pronunciation rules to eSpeak. Each language needs a supported phonemizer voice
or precomputed IPA text marked with `[IPA]`.

The first fine-tuning run can extend the vocabulary and language list while
loading from X-Voice. A later stage can extend either list again with
`--init-from <previous-stage-checkpoint>`; the saved checkpoint records token
strings and language codes so rows can be remapped safely. Use `--resume` only
with the exact vocabulary and ordered language list used by that run. Inference
also requires the checkpoint's exact vocabulary and language order.

Example config for adding Bodo while keeping the upstream source language IDs:

```yaml
model:
  vocab_path: data/ipa_vocab.txt
  xvoice_hf_languages: [bg, cs, da, de, el, en, es, et, fi, fr, hr, hu, id, it, ja, ko, lt, lv, mt, nl, pl, pt, ro, ru, sk, sl, sv, th, vi, zh]
  languages: [bg, cs, da, de, el, en, es, et, fi, fr, hr, hu, id, it, ja, ko, lt, lv, mt, nl, pl, pt, ro, ru, sk, sl, sv, th, vi, zh, brx]
```

Keep `xvoice_hf_languages` equal to the ordered language list from the base
X-Voice checkpoint. Append new codes to `languages`; do not append them to the
source list.

## Slurm HPC jobs

The scripts under `scripts/hpc/` submit three dependent jobs: calibration,
feature-cache preparation, then training. Edit `PROJECT_ROOT`, `PYTHON`, `MANIFEST`, and
`RUN_ROOT` near the top of `scripts/hpc/submit_slurm.sh` for your cluster. The
repo can live in your home directory; put audio and run artifacts on storage
visible to all allocated nodes. `MANIFEST` points to the CSV made after you
download and unpack your Hugging Face dataset. This project expects a CSV with
`audio,text,language` columns; it does not infer audio/text pairs from a Hub
dataset repository automatically.

Calibration needs the training manifest and its raw audio files, plus the Mimi
checkpoint named by `codec.hf_repo` in the config. The calibration job creates
`$RUN_ROOT/calibration/calibration.pt` itself. The next job builds
`$RUN_ROOT/cache`; after it succeeds, Slurm starts training automatically.
No calibration file or text vocabulary is needed beforehand. Training uses
the generated calibration and cache. Leave `VOCAB_PATH` empty to load the pinned X-Voice vocabulary from
Hugging Face automatically; set it only when using your own compatible
`ipa_v6` vocabulary, and ensure that path is visible on the compute node.
`RUN_CONFIG` is generated inside `RUN_ROOT` from `BASE_CONFIG`, with the
language, vocabulary, frontend, and LoRA overrides applied.

The HPC script enables LoRA on Linear layers inside all DiT transformer blocks
with rank 8 and alpha 16. `FREEZE_PRETRAINED=0` keeps every pretrained
parameter trainable alongside the LoRA adapters, so this configuration does
full backbone fine-tuning plus LoRA. Change `LORA_RANK`/`LORA_ALPHA` to tune
adapter capacity. LoRA weights are saved in the normal checkpoints and resume
requires the same LoRA settings.

Edit Slurm resource requests, language IDs, calibration sample count, and
freeze depth in `scripts/hpc/submit_slurm.sh`. For a bounded smoke run, set
`SMOKE_TEST=1` and point `MANIFEST` at a subset containing about one hour of
audio. Smoke mode caps calibration at eight utterances, uses two Jacobian
examples with eight frames and two probes, trains for ten steps with one GPU,
and sets job limits of 8 minutes for calibration, 12 for cache preparation,
and 10 for training. The Slurm limits stop jobs that exceed those windows;
actual completion within 30 minutes depends on cluster startup, model download,
GPU speed, and audio decode performance. Use `SMOKE_TEST=0` for a real run.

Set `CALIBRATION_UTTERANCES=0` to use the full manifest. Set
`UNFREEZE_FIRST_N_BLOCKS` and `UNFREEZE_LAST_N_BLOCKS` to choose trainable
boundary blocks when `FREEZE_PRETRAINED=1`; the submitted config currently sets
`FREEZE_PRETRAINED=0`, so all transferred parameters train. The training job
uses single-node DDP, with one process per requested GPU. The environment must
have this project installed and the manifest, cache, checkpoint, and output
paths must be visible on shared storage.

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
files. They must be accessible to every training rank on the single host.
Treat them as read-only while training.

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
`batch_size` is 2 and `gradient_accumulation_steps` is 1. On one GPU the
effective batch is `batch_size × gradient_accumulation_steps`.

## Run Stage 1 on multiple GPUs

Launch one process per GPU from the project environment. Set `N_GPUS` to the
number of GPUs to use:

```bash
N_GPUS=2
torchrun --standalone --nnodes=1 --nproc_per_node="$N_GPUS" \
  "$(command -v hcfm-train)" \
  --manifest data/train.csv \
  --cache data/cache \
  --calibration artifacts/calibration/calibration.pt \
  --output artifacts/stage1-ddp \
  --steps 50000 \
  --freeze-pretrained \
  --config config.yaml \
  --device cuda
```

`--device cuda` is resolved to each process's `LOCAL_RANK`. Batch size in
`config.yaml` is **per GPU**. The effective batch is
`batch_size × N_GPUS × gradient_accumulation_steps`; account for this when
comparing runs or tuning the learning rate. DDP synchronizes gradients after
the final microbatch in each accumulation step.

Rank 0 writes `step_<n>.pt` and `latest.pt` under the shared output directory
at the configured save interval. Checkpoints contain model/optimizer/scheduler
state, scaler, per-rank RNG and sampler positions, calibration, pretrained
source/key metadata, and the freeze setting.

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
steps. For DDP `--resume`, relaunch with the same process count and training
configuration so each rank can restore its RNG and sampler position. To change
the GPU count or begin Stage 2, use `--init-from` with the saved checkpoint;
this loads model weights but intentionally starts a fresh optimizer and
scheduler.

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

## Operational limits and validation

- The documented launch is single-node `torchrun` with CUDA/NCCL. Multi-node
  execution and `accelerate launch` are not tested or documented.
- `--resume` requires the same world size and training configuration. Use
  `--init-from` to continue model weights with a different process count;
  optimizer and scheduler state restart.
- The sampler pads shards when the number of manifest rows is not divisible
  by the world size, so a few examples may repeat in an epoch.
- Feature preparation and calibration still run once, on one selected device.
- Run a short two-GPU smoke job first. Confirm both GPUs are active, logs show
  synchronized training, only rank 0 writes checkpoints, and resume succeeds
  before a long run.
