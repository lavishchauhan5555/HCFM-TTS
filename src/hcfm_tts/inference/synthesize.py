from __future__ import annotations

import torch

from .._sampling import finalize_semantic_tokens
from ..data.text import XVoiceTextTokenizer, encode_text
from ..models.hcfm_dit import HCFMDiT
from ..training.calibration import LatentCalibration
from ..training.flow import cosine_unmask_probability


@torch.inference_mode()
def synthesize(model: HCFMDiT, codec, calibration: LatentCalibration, text: str,
               reference: torch.Tensor, duration_seconds: float | None = None, steps: int = 8,
               text_cfg: float = 2.0, audio_cfg: float = 2.0, remask_rate: float = 0.15,
               remask_start: float = 0.2, remask_end: float = 0.7,
               remask_confidence_threshold: float = 0.35, language: str = "en",
               ipa_backend: str = "grapheme",
               text_tokenizer: XVoiceTextTokenizer | None = None):
    if steps < 1:
        raise ValueError("steps must be positive.")
    if text_tokenizer is None:
        raise ValueError("Synthesis requires the X-Voice vocabulary tokenizer.")

    device = next(model.parameters()).device
    if reference.ndim == 2:
        reference = reference[None]
    reference = reference.to(device)
    features = codec.encode(reference)
    reference_latent = features.latent
    reference_residual = features.tiers[1] + features.tiers[2]
    ref_len = reference_latent.shape[1]
    if duration_seconds is None:
        duration_seconds = max(1.0, len(text) / 12.0)
    target_len = max(4, int(duration_seconds * codec.frame_rate))
    total_len = ref_len + target_len
    acoustic = torch.randn(1, total_len, codec.latent_dim, device=device)
    acoustic[:, :ref_len] = calibration.whiten(reference_residual)
    semantic = torch.full((1, total_len), codec.model.cardinality, dtype=torch.long, device=device)
    semantic[:, :ref_len] = features.semantic
    text_ids = encode_text(text, device, text_tokenizer, language=language,
                           ipa_backend=ipa_backend)
    if language not in model.dit.lang_to_id:
        raise ValueError(f"Unknown X-Voice language code {language!r}; expected one of {model.dit.languages}.")
    language_ids = torch.tensor([model.dit.lang_to_id[language]], device=device)
    times = torch.linspace(0, 1, steps + 1, device=device)

    def guided_predictions(time: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        time = time.expand(1)
        noisy_input = acoustic.clone()
        noisy_input[:, :ref_len] = 0.0
        semantic_without_prompt = semantic.clone()
        semantic_without_prompt[:, :ref_len] = codec.model.cardinality
        null_prompt = torch.zeros_like(acoustic)
        logits_uncond, v_uncond = model(
            noisy_input,
            null_prompt,
            torch.zeros_like(text_ids),
            time,
            semantic_tokens=semantic_without_prompt,
            language_ids=language_ids,
            drop_audio_cond=True,
            drop_text=True,
            drop_lang=True,
        )
        logits_text, v_text = model(
            noisy_input,
            null_prompt,
            text_ids,
            time,
            semantic_tokens=semantic_without_prompt,
            language_ids=language_ids,
            drop_audio_cond=True,
            drop_text=False,
            drop_lang=False,
        )
        logits_full, v_full = model(
            noisy_input,
            torch.cat(
                [calibration.whiten(reference_residual), null_prompt[:, ref_len:]],
                1,
            ),
            text_ids,
            time,
            semantic_tokens=semantic,
            language_ids=language_ids,
            drop_audio_cond=False,
            drop_text=False,
            drop_lang=False,
        )
        velocity = v_uncond + text_cfg * (v_text - v_uncond) + audio_cfg * (v_full - v_text)
        logits = logits_uncond + text_cfg * (logits_text - logits_uncond) + audio_cfg * (
            logits_full - logits_text
        )
        return logits, velocity

    for index in range(steps):
        t, next_t = times[index], times[index + 1]
        masked = semantic.eq(codec.model.cardinality)
        logits, velocity = guided_predictions(t)
        acoustic[:, ref_len:] += (next_t - t) * velocity[:, ref_len:]
        probs = cosine_unmask_probability(next_t).item()
        jump = ((probs - cosine_unmask_probability(t).item()) / max(1e-6, 1 - cosine_unmask_probability(t).item()))
        candidates = masked[:, ref_len:]
        sample = torch.distributions.Categorical(logits=logits[:, ref_len:].float()).sample()
        unmask = torch.rand_like(candidates.float()) < jump
        semantic[:, ref_len:] = torch.where(unmask & candidates, sample, semantic[:, ref_len:])
        if remask_start <= float(t) <= remask_end:
            confidence = logits[:, ref_len:].softmax(-1).amax(-1)
            remask_probability = remask_rate * float(next_t - t)
            remask = (torch.rand_like(confidence) < remask_probability) & (confidence < remask_confidence_threshold)
            semantic[:, ref_len:] = semantic[:, ref_len:].masked_fill(remask, codec.model.cardinality)
    remaining = semantic[:, ref_len:].eq(codec.model.cardinality)
    if remaining.any():
        final_logits, _ = guided_predictions(torch.ones((), device=device))
        semantic = finalize_semantic_tokens(
            semantic, final_logits, ref_len, codec.model.cardinality
        )
    # Build the semantic latent from the first Mimi codebook and combine it with generated acoustic residual.
    codes = torch.zeros((1, codec.codebooks, total_len), dtype=torch.long, device=device)
    codes[:, 0] = semantic
    semantic_latent = codec.model.quantizer.decode(codes[:, :1]).transpose(1, 2)
    generated_residual = calibration.unwhiten(acoustic[:, ref_len:])
    full_latent = torch.cat([reference_latent, semantic_latent[:, ref_len:] + generated_residual], dim=1)
    waveform = codec.decode_latent(full_latent, samples=reference.shape[-1] + int(duration_seconds * codec.sample_rate))
    return waveform
