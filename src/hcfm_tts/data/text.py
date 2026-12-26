from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from pathlib import Path
from typing import Mapping

import torch
from huggingface_hub import hf_hub_download


_IPA_MARKERS = ("[IPA]", "[PHON]")
_LANGUAGE_ALIASES = {
    "en": "en-us",
    "fr": "fr-fr",
    "pt": "pt-br",
    "zh": "cmn",
}
_SYMBOLS_MAPPING = {
    "......": "…",
    "...": "…",
    "：": ":",
    "，": ",",
    "。": ".",
    "！": "!",
    "？": "?",
    "；": ";",
    "、": ",",
    "‘": "'",
    "’": "'",
    "（": "(",
    "）": ")",
    "～": "-",
    "_": "-",
    "“": "'",
    "”": "'",
    "«": "'",
    "»": "'",
    "《": "[",
    "》": "]",
    "「": "[",
    "」": "]",
    "【": "[",
    "】": "]",
    "¿": "?",
    "¡": "!",
    "‧": "·",
}
_SYMBOLS_RE = re.compile(
    "|".join(re.escape(symbol) for symbol in sorted(_SYMBOLS_MAPPING, key=len, reverse=True))
)
_IPA_NORMALIZATION_MAP = {
    "eɪɛ": "eɪ|ɛ",
    "zeɪɛ": "z|eɪ|ɛ",
    "teɪɛ": "t|eɪ|ɛ",
    "əeɪ": "ə|eɪ",
    "aɪɛ": "aɪ|ɛ",
    "taɪ": "t|aɪ",
    "jap": "ja|p",
    "jud": "ju|d",
    "jaɛ": "ja|ɛ",
    "ʃja": "ʃ|ja",
    "jat": "ja|t",
    "ɑja": "ɑ|ja",
    "əlɹ": "əl|ɹ",
    "əlf": "əl|f",
    "oʊw": "oʊ|w",
    "daʊ": "d|aʊ",
    "meɪ": "m|eɪ",
    "taʊ": "t|aʊ",
    "daɪ": "d|aɪ",
    "nɡ": "ŋ",
}
_IPA_NORMALIZATION_RE = re.compile(
    "|".join(
        re.escape(token)
        for token in sorted(_IPA_NORMALIZATION_MAP, key=len, reverse=True)
    )
)
_IPA_TOKEN_RE = re.compile(r"([a-zA-Z\u00C0-\u02AF]+)|(.)")
_GARBAGE_RE = re.compile(r"[&ㄜでかすπ%@]")
_LOGGER = logging.getLogger(__name__)


def _normalize_text(text: str) -> str:
    text = " ".join(unicodedata.normalize("NFKC", text).split())
    if not text:
        raise ValueError("Text cannot be empty.")
    return text


def _clean_phonemizer_input(text: str) -> str:
    text = "".join(
        " " if unicodedata.category(char)[0] in {"C", "Z"} else char
        for char in text
    )
    text = _SYMBOLS_RE.sub(lambda match: _SYMBOLS_MAPPING[match.group(0)], text)
    text = re.sub(r"([,.:;!?…—])", r" \1 ", text)
    return re.sub(r"\s+", " ", text).strip()


def _clean_ipa(text: str) -> str:
    text = re.sub(r"[\[\](){}]", " ", text)
    text = re.sub(r",(?!\s)", "ˌ", text)
    text = _GARBAGE_RE.sub("", text)
    text = _IPA_NORMALIZATION_RE.sub(
        lambda match: _IPA_NORMALIZATION_MAP[match.group(0)], text
    )
    text = re.sub(r"\|+", "|", text)
    text = re.sub(r" \| ", " ", text)
    text = re.sub(r"^\||\|$", "", text)
    return re.sub(r"\s+", " ", text).strip()


def phonemize_text(text: str, language: str = "en", ipa_backend: str = "phonemizer") -> str:
    """Normalize text and return IPA, or pass through explicit IPA text."""
    text = _normalize_text(text)
    for marker in _IPA_MARKERS:
        if text.startswith(marker):
            explicit_ipa = text[len(marker):].strip()
            if not explicit_ipa:
                raise ValueError(f"{marker} input cannot be empty.")
            return _clean_ipa(unicodedata.normalize("NFKC", explicit_ipa))

    if ipa_backend == "grapheme":
        return text
    if ipa_backend == "phonemizer":
        try:
            from phonemizer import phonemize
            from phonemizer.separator import Separator
        except ImportError as exc:
            raise RuntimeError(
                "The 'phonemizer' IPA backend is required when ipa_backend='phonemizer'."
            ) from exc

        cleaned_text = _clean_phonemizer_input(text)
        language_id = _LANGUAGE_ALIASES.get(language, language)
        phonemes = phonemize(
            [cleaned_text],
            language=language_id,
            backend="espeak",
            separator=Separator(word=" ", syllable="", phone="|"),
            strip=True,
            preserve_punctuation=True,
            njobs=1,
        )
        if not phonemes or not phonemes[0]:
            raise ValueError("IPA phonemization returned no phonemes.")
        return _clean_ipa(unicodedata.normalize("NFKC", phonemes[0]))
    raise ValueError(f"Unknown text frontend: {ipa_backend!r}")


def tokenize_ipa_v6(text: str) -> list[str]:
    """Split phonemized text with the X-Voice ipa_v6 token-boundary rules."""
    text = _GARBAGE_RE.sub("", text)
    text = _IPA_NORMALIZATION_RE.sub(
        lambda match: _IPA_NORMALIZATION_MAP[match.group(0)], text
    )
    tokens: list[str] = []
    words = text.split(" ")
    for word_index, word in enumerate(words):
        if word:
            for phoneme in word.split("|"):
                if not phoneme:
                    continue
                for match in _IPA_TOKEN_RE.finditer(phoneme):
                    alphabetic_chunk, symbol = match.groups()
                    token = alphabetic_chunk or symbol
                    if token is not None:
                        tokens.append(token)
        if word_index < len(words) - 1:
            tokens.append(" ")
    return tokens


class XVoiceTextTokenizer:
    """X-Voice ipa_v6 tokenizer backed by its newline-separated vocabulary."""

    def __init__(self, token_to_id: Mapping[str, int], vocab_sha256: str):
        if not token_to_id or "<pad>" not in token_to_id:
            raise ValueError("X-Voice vocab must contain a '<pad>' token.")
        ids = list(token_to_id.values())
        if len(set(ids)) != len(ids) or sorted(ids) != list(range(len(ids))):
            raise ValueError("X-Voice vocabulary IDs must be unique and contiguous.")
        self.token_to_id = dict(token_to_id)
        self.vocab_size = len(self.token_to_id)
        self.vocab_sha256 = vocab_sha256
        self._reported_oov: set[str] = set()

    @classmethod
    def from_file(cls, path: str | Path) -> "XVoiceTextTokenizer":
        raw = Path(path).read_bytes()
        tokens = raw.decode("utf-8-sig").splitlines()
        if not tokens or any(token == "" for token in tokens):
            raise ValueError(f"Vocabulary file is empty or contains blank tokens: {path}")
        if len(set(tokens)) != len(tokens):
            raise ValueError(f"Vocabulary file contains duplicate tokens: {path}")
        return cls(
            {token: index for index, token in enumerate(tokens)},
            hashlib.sha256(raw).hexdigest(),
        )

    @classmethod
    def from_huggingface(
        cls,
        repo_id: str,
        filename: str,
        revision: str = "main",
    ) -> "XVoiceTextTokenizer":
        path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
        )
        return cls.from_file(path)

    @classmethod
    def from_config(cls, model_config: Mapping[str, object]) -> "XVoiceTextTokenizer":
        vocab_path = model_config.get("vocab_path")
        if vocab_path is not None:
            if not isinstance(vocab_path, (str, Path)) or not str(vocab_path).strip():
                raise ValueError("model.vocab_path must be a non-empty local vocabulary path.")
            return cls.from_file(vocab_path)

        repo_id = model_config.get("xvoice_hf_repo")
        filename = model_config.get("xvoice_hf_vocab_file", "XVoice_Base_Stage1/vocab.txt")
        revision = model_config.get("xvoice_hf_revision", "main")
        if not isinstance(repo_id, str) or not isinstance(filename, str) or not isinstance(revision, str):
            raise ValueError("X-Voice vocabulary repo, filename, and revision must be strings.")
        return cls.from_huggingface(repo_id, filename, revision)

    def encode(
        self,
        text: str,
        language: str = "en",
        ipa_backend: str = "phonemizer",
    ) -> list[int]:
        normalized_input = _normalize_text(text)
        explicit_ipa = normalized_input.startswith(_IPA_MARKERS)
        ipa = phonemize_text(normalized_input, language=language, ipa_backend=ipa_backend)
        if ipa_backend == "grapheme" and not explicit_ipa:
            # Grapheme mode represents plain text as individual vocabulary
            # characters. Do not first join an entire alphabetic word into an
            # OOV token and then rely on the fallback to split it again.
            tokens = list(ipa)
        else:
            tokens = tokenize_ipa_v6(ipa)
        if not tokens:
            raise ValueError("Text frontend produced no X-Voice tokens.")

        ids: list[int] = []
        oov_tokens: set[str] = set()
        pad_id = self.token_to_id["<pad>"]
        for token in tokens:
            token_id = self.token_to_id.get(token, pad_id)
            if token_id == pad_id and token != "<pad>":
                oov_tokens.add(token)
                ids.extend(self.token_to_id.get(char, pad_id) for char in token)
            else:
                ids.append(token_id)

        new_oov_tokens = oov_tokens - self._reported_oov
        if new_oov_tokens:
            examples = ", ".join(repr(token) for token in sorted(new_oov_tokens)[:8])
            _LOGGER.warning(
                "X-Voice vocab does not contain %d token(s), including %s; "
                "using character fallback; unknown characters map to <pad>.",
                len(new_oov_tokens),
                examples,
            )
            self._reported_oov.update(new_oov_tokens)
        return ids


def validate_checkpoint_text_vocab(
    state: Mapping[str, object],
    tokenizer: XVoiceTextTokenizer,
    languages: list[str] | tuple[str, ...] | None = None,
) -> None:
    config = state.get("config")
    model_config = config.get("model", {}) if isinstance(config, Mapping) else {}
    if not isinstance(model_config, Mapping):
        model_config = {}
    if model_config.get("xvoice_hf_vocab_sha256") != tokenizer.vocab_sha256:
        raise ValueError(
            "The checkpoint was trained with a different or legacy text tokenizer. "
            "Use the exact same configured vocabulary file and IPA frontend, "
            "or start a fresh run from X-Voice weights."
        )
    if model_config.get("text_vocab") != tokenizer.vocab_size:
        raise ValueError("Checkpoint text vocabulary size does not match the loaded X-Voice vocab.")
    if languages is not None and list(model_config.get("languages") or []) != list(languages):
        raise ValueError(
            "Checkpoint language IDs do not match model.languages. Keep the same language "
            "order used for training, or initialize a new stage with --init-from."
        )


def encode_text(
    text: str,
    device: torch.device,
    tokenizer: XVoiceTextTokenizer,
    language: str = "en",
    ipa_backend: str = "phonemizer",
) -> torch.Tensor:
    ids = tokenizer.encode(text, language=language, ipa_backend=ipa_backend)
    return torch.tensor([ids], dtype=torch.long, device=device)


def encode_text_batch(
    texts: list[str],
    device: torch.device,
    tokenizer: XVoiceTextTokenizer,
    languages: list[str] | None = None,
    ipa_backend: str = "phonemizer",
) -> torch.Tensor:
    if languages is None:
        languages = ["en"] * len(texts)
    if len(languages) != len(texts):
        raise ValueError("The number of language codes must match the number of texts.")
    rows = [
        tokenizer.encode(text, language=language, ipa_backend=ipa_backend)
        for text, language in zip(texts, languages)
    ]
    if not rows:
        raise ValueError("At least one text sequence is required.")
    width = max(map(len, rows))
    tokens = torch.full((len(rows), width), -1, dtype=torch.long, device=device)
    for row_index, values in enumerate(rows):
        tokens[row_index, :len(values)] = torch.tensor(
            values, dtype=torch.long, device=device
        )
    return tokens
