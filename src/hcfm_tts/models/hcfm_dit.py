from __future__ import annotations

import torch
from torch import nn


class HCFMDiT(nn.Module):
    """HCFM heads and Mimi input contract around the vendored X-Voice DiT."""

    def __init__(self, latent_dim: int, dim: int = 1024, depth: int = 22, heads: int = 16,
                 ff_mult: int = 2, text_vocab: int = 512, semantic_vocab: int = 2048,
                 dropout: float = 0.1, languages: list[str] | None = None):
        super().__init__()
        try:
            from x_voice.model.backbones.dit import DiT
        except ImportError as exc:
            raise RuntimeError("Could not import the bundled X-Voice DiT. Install project dependencies.") from exc
        self.dit = DiT(
            dim=dim, depth=depth, heads=heads, ff_mult=ff_mult, mel_dim=latent_dim,
            text_num_embeds=text_vocab, text_dim=dim // 2, dropout=dropout,
            conv_layers=4, attn_backend="torch", attn_mask_enabled=True, use_ctc=False, languages=languages,
            text_embedding_average_upsampling=True,
            text_infill_lang_type="ada" if languages else None,
            time_infill_lang_type="time_concat" if languages else None,
            lang_dim=dim // 2, lang_dim_in_t=dim // 2, share_lang_embed=True,
            drop_lang_in_time=True,
        )
        self.semantic_embedding = nn.Embedding(semantic_vocab + 1, latent_dim)
        self.semantic_head = nn.Linear(dim, semantic_vocab)
        self.acoustic_skip = nn.Linear(latent_dim, latent_dim, bias=False)
        nn.init.zeros_(self.acoustic_skip.weight)
        self._dit_hidden = None
        self.dit.norm_out.register_forward_hook(self._capture_hidden)

    def _capture_hidden(self, _module, _inputs, output):
        self._dit_hidden = output

    def forward(self, noisy, prompt_cond, text, time, semantic_tokens=None, **kwargs):
        acoustic_state = noisy
        if semantic_tokens is not None:
            noisy = noisy + self.semantic_embedding(semantic_tokens)
        features = self.dit(noisy, prompt_cond, text, time, **kwargs)
        if self._dit_hidden is None:
            raise RuntimeError("X-Voice DiT did not expose its normalized hidden state.")
        velocity = features + self.acoustic_skip(acoustic_state)
        return self.semantic_head(self._dit_hidden), velocity
