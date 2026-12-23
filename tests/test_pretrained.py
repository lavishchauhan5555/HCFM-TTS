import torch
from torch import nn

from hcfm_tts._training_utils import set_parameters_trainable
from hcfm_tts.models import pretrained


class TinyDiT(nn.Module):
    def __init__(self):
        super().__init__()
        self.text_embed = nn.Module()
        self.text_embed.text_embed = nn.Embedding(5, 2)
        self.proj = nn.Linear(2, 2, bias=False)


def test_loader_remaps_shared_vocab_rows_and_keeps_new_rows_initialized(monkeypatch):
    model = TinyDiT()
    initial_embedding = model.text_embed.text_embed.weight.detach().clone()
    source_embedding = torch.tensor(
        [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]]
    )
    source_projection = torch.full_like(model.proj.weight, 3.0)
    monkeypatch.setattr(pretrained, "hf_hub_download", lambda **_kwargs: "checkpoint.safetensors")
    monkeypatch.setattr(
        pretrained,
        "load_file",
        lambda *_args, **_kwargs: {
            "module.text_embed.text_embed.weight": source_embedding,
            "module.proj.weight": source_projection,
        },
    )
    source_vocab = {"a": 0, "b": 1, "<pad>": 2}
    target_vocab = {"b": 0, "<pad>": 1, "c": 2, "a": 3}

    report = pretrained.load_xvoice_dit_weights(
        model,
        "repo",
        "checkpoint.safetensors",
        vocab_mapping=(source_vocab, target_vocab),
        partially_loaded_keys=("text_embed.text_embed.weight",),
    )

    embedding = model.text_embed.text_embed.weight
    assert torch.equal(embedding[0], source_embedding[0])  # X-Voice filler row
    assert torch.equal(embedding[1], source_embedding[2])  # token "b" plus reserved-row offset
    assert torch.equal(embedding[2], source_embedding[3])  # token "<pad>" plus offset
    assert torch.equal(embedding[3], initial_embedding[3])  # new token "c"
    assert torch.equal(embedding[4], source_embedding[1])  # token "a" plus offset
    assert torch.equal(model.proj.weight, source_projection)
    assert report.loaded == 2
    assert report.skipped == 0
    assert report.loaded_parameter_keys == ("proj.weight",)
    assert report.remapped_parameter_keys == ("text_embed.text_embed.weight",)

    set_parameters_trainable(model, report.loaded_parameter_keys, trainable=False)

    assert not model.proj.weight.requires_grad
    assert model.text_embed.text_embed.weight.requires_grad
