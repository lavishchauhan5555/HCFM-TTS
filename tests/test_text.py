from pathlib import Path
import runpy

import pytest
import torch


_text_module = runpy.run_path(
    str(Path(__file__).parents[1] / "src" / "hcfm_tts" / "data" / "text.py")
)
XVoiceTextTokenizer = _text_module["XVoiceTextTokenizer"]
encode_text = _text_module["encode_text"]
encode_text_batch = _text_module["encode_text_batch"]
validate_checkpoint_text_vocab = _text_module["validate_checkpoint_text_vocab"]


def _tokenizer(tmp_path):
    vocab_path = tmp_path / "vocab.txt"
    vocab_path.write_text(" \n<pad>\nh\ne\no\n", encoding="utf-8")
    return XVoiceTextTokenizer.from_file(vocab_path)


def test_encode_text_uses_xvoice_vocab_and_ipa_v6_token_boundaries(tmp_path):
    tokenizer = _tokenizer(tmp_path)

    encoded = encode_text(
        "[IPA]h|e o",
        torch.device("cpu"),
        tokenizer,
        ipa_backend="phonemizer",
    )

    assert encoded.tolist() == [[2, 3, 0, 4]]
    assert tokenizer.vocab_size == 5
    assert len(tokenizer.vocab_sha256) == 64


def test_from_config_loads_local_vocabulary(tmp_path):
    vocab_path = tmp_path / "custom_vocab.txt"
    vocab_path.write_text("<pad>\na\nb\n", encoding="utf-8")

    tokenizer = XVoiceTextTokenizer.from_config({"vocab_path": str(vocab_path)})

    assert tokenizer.vocab_size == 3
    assert tokenizer.token_to_id == {"<pad>": 0, "a": 1, "b": 2}


def test_from_config_rejects_empty_local_vocabulary_path():
    with pytest.raises(ValueError, match="non-empty local vocabulary path"):
        XVoiceTextTokenizer.from_config({"vocab_path": ""})


def test_encode_text_batch_uses_negative_padding_and_warns_for_oov(tmp_path, caplog):
    tokenizer = _tokenizer(tmp_path)

    encoded = encode_text_batch(
        ["[IPA]h|e", "[IPA]z"],
        torch.device("cpu"),
        tokenizer,
        ipa_backend="phonemizer",
    )

    assert encoded.tolist() == [[2, 3], [1, -1]]
    assert "using character fallback" in caplog.text


def test_validate_checkpoint_rejects_legacy_or_different_vocabulary(tmp_path):
    tokenizer = _tokenizer(tmp_path)
    checkpoint = {"config": {"model": {
        "text_vocab": tokenizer.vocab_size,
        "xvoice_hf_vocab_sha256": tokenizer.vocab_sha256,
    }}}

    validate_checkpoint_text_vocab(checkpoint, tokenizer)
    checkpoint["config"]["model"]["xvoice_hf_vocab_sha256"] = "different"
    with pytest.raises(ValueError, match="different or legacy text tokenizer"):
        validate_checkpoint_text_vocab(checkpoint, tokenizer)
