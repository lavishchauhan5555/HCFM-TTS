from pathlib import Path
import runpy

import torch


_text_module = runpy.run_path(
    str(Path(__file__).parents[1] / "src" / "hcfm_tts" / "data" / "text.py")
)
encode_text = _text_module["encode_text"]
encode_text_batch = _text_module["encode_text_batch"]


def test_encode_text_preserves_multilingual_utf8_bytes():
    text = "ʃɕ"

    encoded = encode_text(text, torch.device("cpu"))

    assert encoded.tolist() == [list(text.encode("utf-8"))]
    assert all(0 <= token < 256 for token in encoded[0].tolist())


def test_encode_text_batch_pads_bytes_without_changing_token_ids():
    encoded = encode_text_batch(["a", "ʃ"], torch.device("cpu"))

    assert encoded.tolist() == [[ord("a"), -1], list("ʃ".encode("utf-8"))]
