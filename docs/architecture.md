# HCFM-TTS implementation map

This note separates the supplied monograph's design instructions from the implementation choices requested in chat.

## Requirements taken from the monograph

- Freeze the audio codec; train the text/audio generative model around its representation.
- Calibrate the continuous acoustic representation with full-covariance ZCA and an estimated decoder-Jacobian diagonal metric. Anneal that metric toward identity during flow training.
- Use bounded, staggered cosine schedules for grouped residual tiers and logit-normal flow-time sampling.
- Model the first semantic codebook with a masked discrete process that can remask uncertain predictions; model acoustic residuals with continuous flow matching.
- Train with reference audio context, prompt perturbation, text/audio conditioning dropout, and decode through the native codec decoder.
- Evaluate ablations and speech quality/intelligibility metrics before treating the paper's expected speed or quality gains as established.

## Choices explicitly requested by the user

- Use the X-Voice DiT implementation and initialize it from X-Voice Hugging Face weights.
- Use Mimi from Kyutai's Moshi repository as the frozen codec.
- Adapt required layers and interfaces to the proposed HCFM architecture.

## Concrete mapping in this repository

| Stage | Code | Behavior |
| --- | --- | --- |
| Audio representation | `src/hcfm_tts/codec/mimi.py` | Loads official Mimi weights from a Moshi model repository; encodes at 24 kHz; uses Mimi codebook 0 for semantics and groups subsequent quantizer contributions as two acoustic tiers. |
| Calibration | `src/hcfm_tts/training/calibration.py`, `src/hcfm_tts/cli.py` | Fits ZCA on the summed acoustic residual and estimates decoder sensitivity using Rademacher VJPs. |
| Flow path | `src/hcfm_tts/training/flow.py` | Three cosine tier schedules; semantic masking schedule; logit-normal time sampling; decoder-metric weighted flow loss. |
| Backbone | `src/x_voice/model/backbones/dit.py`, `src/hcfm_tts/models/` | Uses the bundled upstream X-Voice DiT implementation; loads exact key/shape-compatible tensors from the HF X-Voice Stage-1 safetensors; adds semantic embedding/classifier heads and a zero-initialized acoustic skip. |
| Training | `src/hcfm_tts/training/train.py` | Discrete masked semantic prediction plus continuous acoustic flow matching, audio prompt prefix, prompt jitter, and modality dropout. |
| Inference | `src/hcfm_tts/inference/synthesize.py` | Three-way text/audio CFG, semantic unmasking with confidence remasking, Euler residual integration, Mimi decoder output. |

## Explicit adaptation from the PDF's idealized formulation

The monograph's equations treat the codec as if it had a single continuous latent `z`, a semantic embedding that can be directly subtracted, and an arbitrary continuous decoder input. Mimi's public API instead provides discrete `[batch, codebook, frame]` indices, codebook-summed latents, and a decoder that can accept continuous summed latents through its encoder-rate conversion and decoder modules. Accordingly, this code defines semantics as codebook 0 and defines the acoustic residual as the sum of codebooks 1–7. Calibration is fit on that acoustic residual, and generated residuals are de-whitened before being added to the semantic codebook latent. The codec remains frozen.

Mimi's first codebook is WavLM-distilled; that supports the semantic-stream choice, but it does not establish that every Mimi residual tier has the precise phonetic/pitch/texture meaning assigned to tiers in the monograph. Those grouped meanings must be checked empirically.

The upstream DiT source is vendored under `src/x_voice/` with trailing-whitespace-only normalization; HCFM-specific code lives in `src/hcfm_tts/models/`. The X-Voice checkpoint was trained for mel-spectrogram flow and its native inference path uses a vocoder. HCFM changes the DiT's input/output width and prediction objectives. The loader therefore transfers only matching parameter tensors; new or incompatible projections are learned during HCFM training. Training and inference load X-Voice's `ipa_v6` vocabulary from the same repository and pinned revision as the DiT checkpoint. Text is normalized, optionally phonemized by eSpeak, split using `ipa_v6` token boundaries, and mapped to zero-based vocabulary IDs; the DiT shifts these IDs by one and reserves `-1` for batch padding. Unknown tokens produce warnings and use character fallback, then `<pad>` for unknown characters. The configurable `grapheme` frontend skips phonemization but uses the same vocabulary. This implementation does not include upstream's language-specific Chinese, Thai, Japanese, and Korean frontends. Output duration still uses a simple character-rate estimate rather than X-Voice's duration predictor.

## Current limits to address during training integration

- The starter train loop uses a random prefix from the same utterance as the reference. For multi-speaker datasets, change the dataset contract to supply an independent speaker prompt and target utterance.
- The implementation is a first research scaffold, not a reproduced result. The model should be trained, debugged against Mimi encode/decode reconstructions, and evaluated with the PDF's ablation ladder.
- The initial checkpoint loading path expects the published Stage-1 safetensors file and loads the matching tensors in `model.dit`; verify the loaded-tensor report after installing the upstream X-Voice package and selecting the exact HF checkpoint revision.
