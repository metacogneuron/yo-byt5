"""Load a system with its weights stored in 4 bits by bitsandbytes.

The kind "bnb4-full" is bitsandbytes NF4 on the GPU with every linear layer
of the encoder and decoder blocks in 4 bits. For T5 models transformers
keeps the second matrix of every feed-forward layer ("wo") in floating
point by default; here "wo" is in 4 bits as well. The embedding matrix and
the output layer stay in floating point.
"""

import types
from contextlib import contextmanager

import torch
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, BitsAndBytesConfig,
                          MT5ForConditionalGeneration, T5ForConditionalGeneration)

KIND = "bnb4-full"
MB = 1e6


@contextmanager
def _nothing_kept_in_fp32():
    classes = (T5ForConditionalGeneration, MT5ForConditionalGeneration)
    kept = [c._keep_in_fp32_modules for c in classes]
    for c in classes:
        c._keep_in_fp32_modules = None
    try:
        yield
    finally:
        for c, k in zip(classes, kept):
            c._keep_in_fp32_modules = k


def _gated_forward(self, hidden_states):
    hidden_states = self.act(self.wi_0(hidden_states)) * self.wi_1(hidden_states)
    return self.wo(self.dropout(hidden_states))


def _plain_forward(self, hidden_states):
    return self.wo(self.dropout(self.act(self.wi(hidden_states))))


def keep_float_inputs(model):
    """Give every feed-forward layer a forward pass that leaves its activations in floating point.

    The forward pass of transformers casts the input of "wo" to the storage
    type of the weights of "wo". bitsandbytes stores 4-bit weights as unsigned
    8-bit integers, so that cast turns the activations into integers. Returns
    the number of layers changed.
    """
    changed = 0
    for module in model.modules():
        name = type(module).__name__
        if name.endswith("DenseGatedActDense"):
            module.forward = types.MethodType(_gated_forward, module)
        elif name.endswith("DenseActDense"):
            module.forward = types.MethodType(_plain_forward, module)
        else:
            continue
        changed += 1
    return changed


def load_4bit(repo_id, revision):
    """Return (tokenizer, model, device) with the weights of the blocks in 4 bits."""
    tok = AutoTokenizer.from_pretrained(repo_id, revision=revision)
    config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                bnb_4bit_compute_dtype=torch.float32)
    with _nothing_kept_in_fp32():
        model = AutoModelForSeq2SeqLM.from_pretrained(
            repo_id, revision=revision, quantization_config=config, device_map={"": 0})
    keep_float_inputs(model)
    return tok, model.eval(), "cuda"


def storage_report(model):
    """Count the linear layers by storage type and measure the size of the model."""
    layers = {}
    for module in model.modules():
        name = f"{type(module).__module__}.{type(module).__name__}"
        if name.endswith((".Linear", ".Linear4bit")):
            layers[name] = layers.get(name, 0) + 1
    dtypes = {}
    for module in model.modules():
        if type(module).__name__ in ("Linear", "Linear4bit"):
            weight = module.weight() if callable(module.weight) else module.weight
            key = str(weight.dtype)
            dtypes[key] = dtypes.get(key, 0) + 1
    return {"kind": KIND, "linear_layers": layers, "weight_dtypes": dtypes,
            "size_mb": model.get_memory_footprint() / MB,
            "size_measure": "memory footprint of parameters and buffers"}
