import pytest
from torch import nn

from hcfm_tts._training_utils import set_parameters_trainable


class ModelWithAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(3, 3)
        self.adapter = nn.Linear(3, 3)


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


def test_unknown_transferred_parameter_fails_explicitly():
    model = ModelWithAdapter()

    with pytest.raises(ValueError, match="not present in the model"):
        set_parameters_trainable(model, ("backbone.missing",), trainable=False)
