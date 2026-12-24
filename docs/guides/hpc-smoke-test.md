# Run the LibriSpeech smoke test on PRAGYA

This walkthrough uses your provided account paths, downloads the
`openslr/librispeech_asr` clean validation split into scratch, exports 16
examples to the manifest/audio layout HCFM needs, then submits calibration,
feature preparation, and a 10-step training job. The run checks that the
pipeline executes; it is not a speech quality evaluation.

Your current paths are:

```text
Home:     /home/ee/visitor/lavishch.visitor
Scratch:  /home/ee/visitor/lavishch.visitor/scratch
HF cache: /home/ee/visitor/lavishch.visitor/scratch/hf_cache
Dataset:  /home/ee/visitor/lavishch.visitor/scratch/datasets
```

## 1. Log in and inspect the cluster environment

Log in to PRAGYA using your normal SSH command. Then run:

```bash
whoami
echo "HOME=$HOME"
echo "SCRATCH=$SCRATCH"
echo "HF_HOME=$HF_HOME"
ls -ld /home/ee/visitor/lavishch.visitor/scratch
ls -ld /home/ee/visitor/lavishch.visitor/scratch/hf_cache
ls -ld /home/ee/visitor/lavishch.visitor/scratch/datasets
module avail 2>&1 | grep -iE 'python|cuda|pytorch'
command -v qsub || true
command -v sbatch || true
```

The script `submit_pbs.sh` is marked for PRAGYA and uses PBS project `ee` and
queue `standard`. Confirm the queue/project against your account documentation.
If PRAGYA instead gives you `sbatch`, use the Slurm script. Do not submit both.

## 2. Clone the project

Replace `<repository-url>` with the Git URL for this project:

```bash
cd /home/ee/visitor/lavishch.visitor
git clone <repository-url> HCFM-TTS
cd /home/ee/visitor/lavishch.visitor/HCFM-TTS
export PROJECT_ROOT=/home/ee/visitor/lavishch.visitor/HCFM-TTS
```

If the project is already cloned there, skip `git clone` and run the `cd` and
`export PROJECT_ROOT` commands.

## 3. Create the environment and install training packages

Use Python/CUDA modules recommended by PRAGYA. Module names differ by
installation, so first list the available names:

```bash
module avail 2>&1 | grep -iE 'python|cuda|pytorch'
```

Then load the exact names from that output. For example, if it lists these
module names, run:

```bash
module load python/3.11
module load cuda/12.1
python --version
```

Use your actual listed module names if they differ from this example.

Python 3.11 or 3.12 is a good choice if available. Create the venv in home:

```bash
python -m venv /home/ee/visitor/lavishch.visitor/venvs/hcfm
source /home/ee/visitor/lavishch.visitor/venvs/hcfm/bin/activate
python -m pip install --upgrade pip
```

Install the PyTorch and torchaudio wheels matching the PRAGYA CUDA/driver
stack. Use the command from the [official PyTorch install selector](https://pytorch.org/get-started/locally/)
or the cluster's own PyTorch instructions. Do this before installing the
project. Then install the project dependencies, training extras, and
Hugging Face Datasets:

```bash
cd /home/ee/visitor/lavishch.visitor/HCFM-TTS
python -m pip install -e '.[train]' datasets
```

The project install includes Moshi/Mimi, Hugging Face Hub, audio and model
utilities, and configuration packages. The `train` extra installs training
packages. `datasets` is needed to download LibriSpeech. This smoke run uses
`grapheme`; phonemizer and eSpeak NG are only needed if you switch to the
phonemizer text frontend for a later run.

Check the installed versions:

```bash
python -c 'import torch, torchaudio, datasets; print("torch", torch.__version__); print("torchaudio", torchaudio.__version__); print("datasets", datasets.__version__); print("cuda available", torch.cuda.is_available())'
```

CUDA can report unavailable on a login node. Check GPU visibility again from
an allocated GPU job.

## 4. Download LibriSpeech into your scratch folders

Use the exact directories you already created. `HF_HOME` is your existing
`scratch/hf_cache`; keep the downloaded Dataset under `scratch/datasets`:

```bash
export SCRATCH=/home/ee/visitor/lavishch.visitor/scratch
export HF_HOME="$SCRATCH/hf_cache"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export DATASET_DIR="$SCRATCH/datasets/librispeech_5h"
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$DATASET_DIR"

python - <<'PY'
import os
from datasets import Audio, load_dataset

ds = load_dataset("openslr/librispeech_asr", "clean", split="validation")
ds = ds.cast_column("audio", Audio(decode=False))
print("Downloaded:", ds)
ds.save_to_disk(os.environ["DATASET_DIR"])
PY
```

This saves the full clean validation split (about five hours). The model's
manifest reader needs separate audio files and a CSV, so export a small subset
for the smoke test:

```bash
python scripts/hpc/prepare_librispeech_smoke.py \
  --dataset-dir "$DATASET_DIR" \
  --output "$SCRATCH/datasets/librispeech-smoke" \
  --max-rows 16
```

Check that the manifest was written and that audio files are present:

```bash
head "$SCRATCH/datasets/librispeech-smoke/train_manifest.csv"
find "$SCRATCH/datasets/librispeech-smoke/audio" -maxdepth 1 -type f | head
```

The manifest has `audio,text,language` columns. Its audio paths are relative
to the manifest, so keep the `librispeech-smoke` folder intact. The saved
Dataset remains at `scratch/datasets/librispeech_5h` and the exported 16 rows
are in `scratch/datasets/librispeech-smoke`.

## 5. Use the HPC scripts configured for your paths

The defaults in these files now use your reported home/scratch directories:

- `scripts/hpc/submit_pbs.sh`
- `scripts/hpc/submit_slurm.sh`

Both point to your home checkout and venv, the exported manifest, and
`scratch/runs/hcfm_librispeech_smoke`. Both use one GPU, 10 training steps,
8 calibration utterances, 2 Jacobian utterances, 8 Jacobian frames, 2 probes,
and the `grapheme` frontend. Both set the Hugging Face model cache to
`scratch/hf_cache` for the compute jobs.

Review PBS project/queue and resource requests before submission:

```bash
grep -E '^(PROJECT_ROOT|PYTHON|MANIFEST|RUN_ROOT|HF_HOME|PBS_PROJECT|PBS_QUEUE|.*TIME|.*MEMORY|TRAIN_GPUS|TRAIN_STEPS)=' \
  scripts/hpc/submit_pbs.sh
```

PBS uses `PBS_PROJECT="ee"` and `PBS_QUEUE="standard"` as current defaults.
Confirm they are correct for your allocation. If the jobs need site modules,
create an activation file with your actual module names and venv activation,
then set `ENV_ACTIVATE` near the top of the submit script. Replace the example
module lines with modules that exist on PRAGYA:

```bash
cat > /home/ee/visitor/lavishch.visitor/hcfm_env.sh <<'SH'
module load python/3.11
module load cuda/12.1
source /home/ee/visitor/lavishch.visitor/venvs/hcfm/bin/activate
SH
```

Replace both module placeholders before using that file. If the venv already
works without modules, leave `ENV_ACTIVATE` empty.

## 6. Submit and monitor the jobs

Set the paths in your current login shell, then submit using the scheduler
available on PRAGYA. For PBS:

```bash
export PROJECT_ROOT=/home/ee/visitor/lavishch.visitor/HCFM-TTS
export SCRATCH=/home/ee/visitor/lavishch.visitor/scratch
export HF_HOME="$SCRATCH/hf_cache"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export RUN_ROOT="$SCRATCH/runs/hcfm_librispeech_smoke"
cd "$PROJECT_ROOT"
bash scripts/hpc/submit_pbs.sh
```

If PRAGYA tells you to use Slurm instead, run `bash scripts/hpc/submit_slurm.sh`
in place of the PBS command. The submitter prints three job IDs: calibration,
feature preparation, and training. Each starts only after the previous job
succeeds.

For PBS, watch the queue and logs:

```bash
qstat -u "$USER"
ls -l "$RUN_ROOT/logs"
tail -f "$RUN_ROOT/logs/calibration.out"
```

For Slurm, use `squeue -u "$USER"`; its log names include job IDs, for example
`calibration-<jobid>.out`. Inspect the matching `.err` file if a job fails.
Successful training should log a nonzero X-Voice tensor transfer count and
loss values, and write:

```bash
ls -lh "$RUN_ROOT/checkpoints/latest.pt"
```

## 7. Interpret the result

The validation examples are used as a tiny training manifest only to check
that the stages run. This does not measure speech quality or generalization.
For real experiments, use training audio for training/calibration and keep a
held-out split separate. The smoke checkpoint and reduced calibration are
only pipeline checks.
