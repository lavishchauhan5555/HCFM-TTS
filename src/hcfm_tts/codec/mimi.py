from __future__ import annotations

from dataclasses import dataclass

import torch
from huggingface_hub import hf_hub_download

try:
    from moshi.models import loaders
except ModuleNotFoundError as exc:
    if exc.name != "moshi":
        raise
    raise RuntimeError(
        "Moshi is required for the Mimi codec. Install it in this Python environment "
        "with `python -m pip install 'moshi>=0.2.5'` or run the Kaggle Moshi setup cell."
    ) from exc


@dataclass
class CodecFeatures:
    codes: torch.Tensor                 # [B, Q, L]
    semantic: torch.Tensor              # [B, L]
    semantic_latent: torch.Tensor       # [B, L, D]
    tiers: tuple[torch.Tensor, ...]     # each [B, L, D], tier contributions
    latent: torch.Tensor                # [B, L, D], summed quantized latent


class MimiCodec:
    """Frozen Mimi wrapper. Continuous latents are represented in Mimi decoder space."""

    def __init__(self, hf_repo: str, device: str = "cuda", codebooks: int = 8):
        self.device = torch.device(device)
        path = hf_hub_download(hf_repo, loaders.MIMI_NAME)
        self.model = loaders.get_mimi(path, device=str(self.device)).eval()
        self.model.set_num_codebooks(codebooks)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.codebooks = codebooks
        self.sample_rate = int(self.model.sample_rate)
        self.frame_rate = float(self.model.frame_rate)
        self.latent_dim = int(self.model.dimension)

    @torch.inference_mode()
    def encode(self, waveform: torch.Tensor) -> CodecFeatures:
        waveform = waveform.to(self.device)
        if waveform.ndim == 2:
            waveform = waveform[:, None, :]
        codes = self.model.encode(waveform)
        latent = self.model.decode_latent(codes)
        semantic_latent = self.model.quantizer.decode(codes[:, :1]).transpose(1, 2).contiguous()
        # Mimi uses a split RVQ: codebook 0 is the WavLM-distilled semantic stream.
        # Partial sums are derived through Mimi's own quantizer lookup tables.
        parts = []
        previous = torch.zeros_like(latent)
        for start, end in ((0, 1), (1, min(3, self.codebooks)), (min(3, self.codebooks), self.codebooks)):
            if start >= end:
                parts.append(torch.zeros_like(latent))
                continue
            partial_codes = codes[:, :end]
            partial = self.model.quantizer.decode(partial_codes)
            contribution = partial - previous
            parts.append(contribution)
            previous = partial
        # API layout is [B, D, L]; HCFM model layout is [B, L, D].
        tier_latents = tuple(part.transpose(1, 2).contiguous() for part in parts)
        return CodecFeatures(
            codes=codes,
            semantic=codes[:, 0],
            semantic_latent=semantic_latent,
            tiers=tier_latents,
            latent=latent.transpose(1, 2).contiguous(),
        )

    def decode_latent(self, latent: torch.Tensor, samples: int | None = None) -> torch.Tensor:
        """Decode a continuous `[B,L,D]` Mimi latent using the native Mimi decoder."""
        emb = latent.transpose(1, 2).to(self.device)
        emb = self.model._to_encoder_framerate(emb)
        if self.model.decoder_transformer is not None:
            (emb,) = self.model.decoder_transformer(emb)
        audio = self.model.decoder(emb)
        if samples is not None:
            audio = audio[..., :samples]
        return audio

    @torch.inference_mode()
    def decode_codes(self, codes: torch.Tensor, samples: int | None = None) -> torch.Tensor:
        audio = self.model.decode(codes.to(self.device))
        if samples is not None:
            audio = audio[..., :samples]
        return audio
