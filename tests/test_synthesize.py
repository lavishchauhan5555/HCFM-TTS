import torch

from hcfm_tts._sampling import finalize_semantic_tokens


def test_finalization_uses_argmax_for_remaining_masks():
    semantic = torch.tensor([[1, 2, 4, 0]])
    logits = torch.tensor([[[9.0, 0.0, 0.0, 0.0],
                            [0.0, 9.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0, 9.0],
                            [9.0, 0.0, 0.0, 0.0]]])

    result = finalize_semantic_tokens(semantic, logits, ref_len=1, mask_id=4)

    assert result.tolist() == [[1, 2, 3, 0]]


def test_finalization_preserves_unmasked_tokens():
    semantic = torch.tensor([[1, 2, 3]])
    logits = torch.zeros((1, 3, 4))

    result = finalize_semantic_tokens(semantic, logits, ref_len=1, mask_id=4)

    assert result.tolist() == [[1, 2, 3]]
