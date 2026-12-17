"""Checks of yobyt5/deploy.py that need no GPU. Run with `PYTHONPATH=. python tests/test_deploy.py`."""

import copy

import torch
from torch import nn
from transformers import (MT5Config, MT5ForConditionalGeneration, T5Config,
                          T5ForConditionalGeneration)

from yobyt5 import deploy


def tiny(model_class, config_class, proj):
    torch.manual_seed(0)
    config = config_class(vocab_size=384, d_model=32, d_kv=8, d_ff=64, num_layers=2,
                          num_decoder_layers=1, num_heads=4, feed_forward_proj=proj,
                          tie_word_embeddings=False, decoder_start_token_id=0)
    return model_class(config).eval()


class IntegerStored(nn.Module):
    """Stands in for a layer whose weights are stored as unsigned 8-bit integers."""

    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1, dtype=torch.uint8), requires_grad=False)
        self.width, self.seen = width, None

    def forward(self, x):
        self.seen = x.dtype
        return x[..., :self.width].float()


def feed_forward_layers(model):
    return [m for m in model.modules() if type(m).__name__.endswith("ActDense")]


def test_same_outputs_in_floating_point():
    ids = torch.randint(3, 300, (2, 12))
    for model_class, config_class in ((T5ForConditionalGeneration, T5Config),
                                      (MT5ForConditionalGeneration, MT5Config)):
        for proj in ("gated-gelu", "relu"):
            model = tiny(model_class, config_class, proj)
            with torch.no_grad():
                reference = model(input_ids=ids, decoder_input_ids=ids).logits
            assert deploy.keep_float_inputs(model) == len(feed_forward_layers(model)) == 3
            with torch.no_grad():
                assert torch.equal(model(input_ids=ids, decoder_input_ids=ids).logits, reference)


def test_inputs_stay_in_floating_point():
    ids = torch.randint(3, 300, (2, 12))
    for proj in ("gated-gelu", "relu"):
        model = tiny(T5ForConditionalGeneration, T5Config, proj)
        for layer in feed_forward_layers(model):
            layer.wo = IntegerStored(32)
        fixed = copy.deepcopy(model)
        deploy.keep_float_inputs(fixed)
        with torch.no_grad():
            model(input_ids=ids, decoder_input_ids=ids)
            fixed(input_ids=ids, decoder_input_ids=ids)
        assert all(l.wo.seen == torch.uint8 for l in feed_forward_layers(model))
        assert all(l.wo.seen == torch.float32 for l in feed_forward_layers(fixed))


def test_class_setting_is_restored():
    classes = (T5ForConditionalGeneration, MT5ForConditionalGeneration)
    before = [c._keep_in_fp32_modules for c in classes]
    assert before == [["wo"], ["wo"]]
    with deploy._nothing_kept_in_fp32():
        assert all(c._keep_in_fp32_modules is None for c in classes)
    assert [c._keep_in_fp32_modules for c in classes] == before


def test_storage_report():
    model = tiny(T5ForConditionalGeneration, T5Config, "gated-gelu")
    report = deploy.storage_report(model)
    assert report["linear_layers"] == {"torch.nn.modules.linear.Linear": 26}
    assert report["weight_dtypes"] == {"torch.float32": 26}
    weights = sum(p.numel() * p.element_size() for p in model.parameters())
    assert report["size_mb"] * deploy.MB >= weights


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
