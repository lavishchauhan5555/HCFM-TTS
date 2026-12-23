# Colab calibration and training notebooks

Use the two notebooks in order:

1. [Calibration notebook](../../notebooks/colab_calibration.ipynb) fits latent statistics from the training manifest and writes the artifact to Google Drive.
2. [Training notebook](../../notebooks/colab_training.ipynb) reads that artifact, prepares the feature cache, checks the IPA vocabulary, and runs training.

## Inputs

Upload `train.csv`, audio, and `vocab.txt` under a Drive folder named `MyDrive/HCFM-TTS` or edit the notebook paths. The manifest needs `audio,text` columns and should include `language` for multilingual data. Relative audio paths resolve from the CSV's folder. Use only training data for calibration; hold validation and test data aside.

The calibration notebook downloads `lavishchauhan5555/indicvoices-r-f5tts` from Kaggle and inspects the extracted `Bodo` folder. Kaggle API credentials are required. Upload `kaggle.json` when prompted; the notebook copies it to the Colab user Kaggle config with restricted permissions and removes the uploaded working copy. Do not commit or share the token. Kaggle download extracts the full dataset archive, so the manifest must select **only files under its Bodo folder** for Bodo rows. If the rest of your multilingual run has other languages, keep their existing rows and replace any existing Bodo rows with this dataset's Bodo rows. Normalize its metadata to `audio,text,language` columns, use `brx` for `language`, add `brx` to `model.languages`, and verify all audio paths resolve. eSpeak NG does not list a Bodo voice, so convert Bodo transcripts to IPA separately and prefix the manifest text with `[IPA]`; this marker bypasses eSpeak. The archive's metadata layout must be inspected in the notebook before creating that manifest; the notebook deliberately does not guess a transcript/audio mapping. Then set the same Drive manifest path in both notebooks.

The notebooks have a `<YOUR_REPOSITORY_URL>` placeholder. Replace it with the repository URL. Pin the same commit in both notebooks for a reproducible run. Select a GPU runtime, mount Drive, and use identical manifest, config, and vocabulary paths in both.

## IPA vocabulary requirements

The implementation uses X-Voice `ipa_v6` tokenization boundaries after phonemization. It is an IPA-oriented tokenizer, not a generic standard IPA character tokenizer. A vocabulary is UTF-8, one unique token per line, includes `<pad>`, and uses zero-based line positions as IDs. Tokens must be compatible with `tokenize_ipa_v6`; build it from the actual phonemized training text. The trainer remaps pretrained X-Voice embedding rows by matching token strings. New tokens get initialized rows.

With transcript text, set `train.ipa_backend` to `phonemizer`; the notebooks install eSpeak NG. Confirm each manifest language maps to an installed eSpeak voice. For precomputed IPA, prefix every text cell with `[IPA]`; this skips phonemization but still applies the project IPA cleanup and token boundaries. Review the training notebook's OOV report. Unknown tokens fall back to constituent character IDs and then `<pad>` when a character is absent, so nonzero OOV output deserves investigation.

## Pipeline checks

- Calibration notebook: GPU is visible; manifest and audio paths resolve; calibration completes; `calibration.pt` and metadata exist; all five calibration tensors are present and nonempty.
- Training notebook: use the same config and vocab; tokenization succeeds for all rows; feature-cache file count equals manifest rows; calibration loads; model reports transferred X-Voice tensors; a loss is produced; checkpoints appear in the Drive output directory.
- Cache files are indexed by CSV row number. Do not reorder or edit the manifest after preparation. Rebuild the cache if it changes.
- The notebook smoke calibration uses only a few utterances and probes. It validates the path, not final calibration quality. Run full calibration in `calibration-final` before the training smoke notebook.
- The three-step training run checks the training path. Change output directory and steps for the real run. Colab disconnects can interrupt compute; Drive artifacts persist.

## Where failures usually occur

| Stage | Typical symptom | Check |
| --- | --- | --- |
| Setup | missing CUDA, package build error | GPU runtime, Python/runtime compatibility, and install output |
| Audio/manifest | file not found or decode error | CSV encoding/columns, relative path base, supported audio files |
| Mimi codec | download or CUDA memory error | internet access, GPU memory; reduce calibration Jacobian batch/probe/frame counts for diagnosis |
| Calibration | no eligible utterance | lower Jacobian frame count for diagnosis or use longer examples |
| Phonemization | unsupported voice or empty IPA | language codes and eSpeak voices; verify `[IPA]` if text is already phonemic |
| Vocabulary | lots of OOV warnings | `ipa_v6` token units, special `<pad>`, exact same file in both notebooks |
| Feature preparation | cache count differs | preparation completed and manifest unchanged |
| Training | no transferred tensors / shape mismatch | compatible X-Voice model dimensions and vocabulary mapping |
| Checkpoint | no saved file in a tiny run | `train.save_every`; set it below smoke steps if an early checkpoint is needed |

The final inference run must also use the same vocabulary file and IPA frontend recorded for training.
