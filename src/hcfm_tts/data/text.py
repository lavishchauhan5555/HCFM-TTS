from __future__ import annotations

import unicodedata

import torch


_IPA_MARKERS = ("[IPA]", "[PHON]")
_TEXT_VOCAB_SIZE = 512


def _text_ids(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def _normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).strip()
    if not text:
        raise ValueError("Text cannot be empty.")
    return text


def phonemize_text(text: str, language: str = "en", ipa_backend: str = "grapheme") -> str:
    """Normalize text or accept an explicit IPA/phoneme representation."""
    text = _normalize_text(text)
    if text.startswith(_IPA_MARKERS):
        marker = next(marker for marker in _IPA_MARKERS if text.startswith(marker))
        return unicodedata.normalize("NFKC", text[len(marker):].strip())
    if ipa_backend == "grapheme":
        return text
    if ipa_backend == "phonemizer":
        try:
            from phonemizer import phonemize
        except ImportError as exc:
            raise RuntimeError(
                "The 'phonemizer' IPA backend is required when ipa_backend='phonemizer'."
            ) from exc
        phonemes = phonemize(
            text,
            language=language,
            backend="espeak",
            strip=True,
            preserve_punctuation=True,
        )
        if not phonemes:
            raise ValueError("IPA phonemization returned no phonemes.")
        return unicodedata.normalize("NFKC", phonemes)
    raise ValueError(f"Unknown IPA backend: {ipa_backend!r}")


def encode_text(text: str, device: torch.device, language: str = "en",
                ipa_backend: str = "grapheme") -> torch.Tensor:
    text = phonemize_text(text, language=language, ipa_backend=ipa_backend)
    return torch.tensor([_text_ids(text)], dtype=torch.long, device=device)


def encode_text_batch(texts: list[str], device: torch.device, languages: list[str] | None = None,
                      ipa_backend: str = "grapheme") -> torch.Tensor:
    languages = languages or ["en"] * len(texts)
    rows = [
        _text_ids(phonemize_text(source, language=language, ipa_backend=ipa_backend))
        for source, language in zip(texts, languages)
    ]
    width = max(map(len, rows))
    tokens = torch.full((len(rows), width), -1, dtype=torch.long, device=device)
    for row, values in enumerate(rows):
        tokens[row, :len(values)] = torch.tensor(values, device=device)
    return tokens
