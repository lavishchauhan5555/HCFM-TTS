import pytest
from torch import nn

from hcfm_tts._training_utils import set_parameters_trainable


class ModelWithAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(3, 3)
        self.adapter = nn.Linear(3, 3)


class ModelWithBoundaryBlocks(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer_blocks = nn.ModuleList(
            [nn.Linear(2, 2, bias=False) for _ in range(3)]
        )
        self.text_embed = nn.Module()
        self.text_embed.text_embed = nn.Embedding(4, 2)


def test_freezes_only_transferred_parameters():
    model = ModelWithAdapter()

    frozen = set_parameters_trainable(
        model,
        ("backbone.weight", "backbone.bias"),
        trainable=False,
    )

    assert frozen == 2
    assert not model.backbone.weight.requires_grad
    assert not model.backbone.bias.requires_grad
    assert model.adapter.weight.requires_grad
    assert model.adapter.bias.requires_grad


def test_keeps_boundary_blocks_and_text_embedding_trainable():
    model = ModelWithBoundaryBlocks()

    frozen = set_parameters_trainable(
        model,
        tuple(name for name, _ in model.named_parameters()),
        trainable=False,
        trainable_prefixes=(
            "transformer_blocks.0.",
            "transformer_blocks.2.",
            "text_embed.text_embed.weight",
        ),
    )

    assert frozen == 1
    assert model.transformer_blocks[0].weight.requires_grad
    assert not model.transformer_blocks[1].weight.requires_grad
    assert model.transformer_blocks[2].weight.requires_grad
    assert model.text_embed.text_embed.weight.requires_grad


def test_unknown_transferred_parameter_fails_explicitly():
    model = ModelWithAdapter()

    with pytest.raises(ValueError, match="not present in the model"):
        set_parameters_trainable(model, ("backbone.missing",), trainable=False)
