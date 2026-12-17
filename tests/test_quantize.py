"""Checks of yobyt5/quantize.py on small cases with known answers.

    python tests/test_quantize.py
"""

import copy

import torch
from transformers import ByT5Tokenizer, T5Config, T5ForConditionalGeneration

from yobyt5 import quantize
from yobyt5.generation import generate
from yobyt5.quantize import gptq, output_error, parse_setting, rtn


def levels_per_row(q):
    return max(len(torch.unique(row)) for row in q)


def test_names():
    s = parse_setting("gptq4-g128-s2")
    assert (s.method, s.bits, s.group, s.part, s.embeddings, s.seed) == ("gptq", 4, 128, "all", False, 2)
    s = parse_setting("rtn3-encoder")
    assert (s.method, s.bits, s.group, s.part) == ("rtn", 3, None, "encoder")
    assert parse_setting("rtn4-emb").embeddings
    assert parse_setting("fp32").method == "fp32"
    for bad in ("rtn", "int8", "gptq4-emb", "rtn4-s1", "rtn4-head"):
        try:
            parse_setting(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} was accepted")


def test_rtn():
    torch.manual_seed(0)
    w = torch.randn(16, 256)
    for bits in (2, 3, 4, 8):
        q = rtn(w, bits)
        assert levels_per_row(q) <= 2 ** bits
        lo = torch.minimum(w.min(1).values, torch.zeros(16))
        hi = torch.maximum(w.max(1).values, torch.zeros(16))
        step = (hi - lo) / (2 ** bits - 1)
        # Inside the grid range a weight moves by at most half a step. The
        # rounded zero point can shift the range by up to half a step more.
        assert ((w - q).abs().max(1).values <= step * 1.0001).all()
        grouped = rtn(w, bits, group=128)
        assert levels_per_row(grouped[:, :128]) <= 2 ** bits
        assert levels_per_row(grouped[:, 128:]) <= 2 ** bits
        assert torch.linalg.norm(w - grouped) <= torch.linalg.norm(w - q)
    assert torch.allclose(rtn(w, 16), w, atol=1e-3)
    # A row of zeros stays zero.
    assert rtn(torch.zeros(2, 8), 4).abs().sum() == 0
    # Zero is always a grid point.
    w[0, 0] = 0
    assert rtn(w, 3)[0, 0] == 0


def test_gptq():
    torch.manual_seed(0)
    rows, columns = 24, 256
    w = torch.randn(rows, columns)
    x = torch.randn(2000, 32).matmul(torch.randn(32, columns)) + 0.1 * torch.randn(2000, columns)
    h = x.t().matmul(x).double()

    # With uncorrelated inputs no error can be moved, so GPTQ equals RTN.
    eye = torch.eye(columns, dtype=torch.float64)
    assert torch.allclose(gptq(w, eye, 4).float(), rtn(w, 4), atol=1e-6)
    assert torch.allclose(gptq(w, eye, 4, group=128).float(), rtn(w, 4, group=128), atol=1e-6)

    for bits in (3, 4):
        for group in (None, 128):
            q = gptq(w, h, bits, group)
            nearest = rtn(w, bits, group)
            assert output_error(w, q, h) < 0.5 * output_error(w, nearest, h)
            if group is None:
                assert levels_per_row(q) <= 2 ** bits
            # The block size only batches the updates. It does not change the result.
            assert torch.allclose(q, gptq(w, h, bits, group, blocksize=256 if group is None else 128),
                                  atol=1e-9)
    assert torch.allclose(gptq(w, h, 4), gptq(w, h, 4, blocksize=32), atol=1e-8)

    # The measured output error equals the error on the inputs themselves.
    q = gptq(w, h, 4)
    direct = ((x.double().matmul((w.double() - q).t())) ** 2).sum() / (x.double().matmul(w.double().t()) ** 2).sum()
    assert abs(direct.item() - output_error(w, q, h)) < 1e-9


def tiny_model():
    torch.manual_seed(0)
    config = T5Config(vocab_size=384, d_model=32, d_kv=8, d_ff=64, num_layers=2,
                      num_decoder_layers=1, num_heads=4, feed_forward_proj="gated-gelu",
                      tie_word_embeddings=False, decoder_start_token_id=0)
    return T5ForConditionalGeneration(config).eval()


def changed(before, after):
    return {k for k in before if not torch.equal(before[k], after[k])}


def test_model():
    tok = ByT5Tokenizer()
    base = tiny_model()
    state = copy.deepcopy(base.state_dict())

    names = lambda part: {n for n, _ in quantize.block_layers(base, part)}
    assert len(names("all")) == 2 * (4 + 3) + 1 * (8 + 3)
    assert names("encoder") | names("decoder") == names("all")
    assert names("attention") | names("ffn") == names("all")
    assert not names("encoder") & names("decoder") and not names("attention") & names("ffn")

    pairs = [("Ile oja titi de", "Ilé ọjà títí dé"), ("Omo ti o ba kawe", "Ọmọ tí ó bá kàwé")] * 8
    batches = []
    for s, t in pairs:
        enc = tok(s, return_tensors="pt")
        batches.append({"input_ids": enc.input_ids, "attention_mask": enc.attention_mask,
                        "labels": tok(text_target=t, return_tensors="pt").input_ids})
    with torch.no_grad():
        reference = base(**batches[0]).logits

    def run(name):
        model = copy.deepcopy(base)
        report = quantize.apply(model, parse_setting(name), batches)
        with torch.no_grad():
            drift = (model(**batches[0]).logits - reference).abs().max().item()
        return model, report, drift

    _, report, drift = run("fp32")
    assert drift == 0 and not report["layers"] and report["size_mb"] == report["fp32_size_mb"]

    model, report, drift8 = run("rtn8")
    assert changed(state, model.state_dict()) == {n + ".weight" for n in names("all")}
    assert report["quantized_parameters"] == sum(state[n + ".weight"].numel() for n in names("all"))
    assert report["size_mb"] < report["fp32_size_mb"]
    _, _, drift3 = run("rtn3")
    assert 0 < drift8 < drift3

    for part in ("encoder", "decoder", "attention", "ffn"):
        model, _, _ = run(f"rtn4-{part}")
        assert changed(state, model.state_dict()) == {n + ".weight" for n in names(part)}

    model, report, _ = run("rtn4-emb")
    assert {"shared.weight", "lm_head.weight"} <= changed(state, model.state_dict())
    assert {r["name"] for r in report["layers"]} == names("all") | {"shared", "lm_head"}

    model, report, _ = run("gptq4")
    assert changed(state, model.state_dict()) == {n + ".weight" for n in names("all")}
    better = sum(r["output_error"] <= r["output_error_rtn"] for r in report["layers"])
    assert better >= 0.9 * len(report["layers"]), f"GPTQ better in {better} of {len(report['layers'])} layers"
    order = [r["name"] for r in report["layers"]]
    assert order.index("encoder.block.1.layer.0.SelfAttention.q") < order.index("decoder.block.0.layer.0.SelfAttention.q")

    out = generate(tok, model, "cpu", ["Ile oja", "Omo ti o ba kawe"], max_length=16, batch_size=2)
    assert len(out) == 2


if __name__ == "__main__":
    for test in (test_names, test_rtn, test_gptq, test_model):
        test()
        print(f"{test.__name__} passed")
