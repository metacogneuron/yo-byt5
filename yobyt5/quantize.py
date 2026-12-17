"""Simulated weight quantization for T5-family models.

Each selected weight matrix is replaced by its quantized values, stored back
in floating point. The model then gives the outputs of a weight-only
low-bit model, up to floating-point rounding, and runs on any hardware.
Activations stay in floating point.

A setting is written as a short name:

    fp32             no quantization
    rtn8             round to nearest, 8 bits, one grid per output row
    rtn4-g128        4 bits, one grid per 128 consecutive weights of a row
    gptq4            GPTQ (Frantar et al., 2023), 4 bits
    gptq4-s1         the same with calibration sample 1
    rtn3-encoder     only the encoder blocks; also decoder, attention, ffn
    rtn4-emb         also the embedding and output matrices

The grid is the asymmetric min-max grid of the GPTQ reference code
(github.com/IST-DASLab/gptq, quant.py): the range of each row or group is
widened to include zero and split into 2**bits - 1 equal steps.
"""

import re
from dataclasses import dataclass

import torch
from torch import nn

PARTS = ("all", "encoder", "decoder", "attention", "ffn")
_NAME = re.compile(r"^(rtn|gptq)(\d+)(?:-g(\d+))?(?:-(encoder|decoder|attention|ffn))?(-emb)?(?:-s(\d+))?$")

# Bits charged for the scale and zero point of one grid when sizing a model.
GRID_OVERHEAD_BITS = 32


@dataclass(frozen=True)
class Setting:
    name: str
    method: str = "fp32"
    bits: int = 32
    group: int | None = None
    part: str = "all"
    embeddings: bool = False
    seed: int = 0


def parse_setting(name):
    if name == "fp32":
        return Setting(name)
    m = _NAME.match(name)
    if not m:
        raise ValueError(f"unknown quantization setting {name!r}")
    method, bits, group, part, emb, seed = m.groups()
    if method == "gptq" and emb:
        raise ValueError("GPTQ is not applied to the embedding and output matrices")
    if seed and method != "gptq":
        raise ValueError("only GPTQ settings take a calibration seed")
    return Setting(name, method, int(bits), int(group) if group else None,
                   part or "all", bool(emb), int(seed) if seed else 0)


# ----------------------------------------------------------------------- grid

def grid_params(w, bits):
    """Scale, zero point and top level of the min-max grid of each row of `w`."""
    maxq = 2 ** bits - 1
    zero_row = torch.zeros(w.shape[0], device=w.device, dtype=w.dtype)
    lo = torch.minimum(w.min(1).values, zero_row)
    hi = torch.maximum(w.max(1).values, zero_row)
    flat = (lo == 0) & (hi == 0)
    lo[flat], hi[flat] = -1, 1
    scale = (hi - lo) / maxq
    zero = torch.round(-lo / scale)
    return scale.unsqueeze(1), zero.unsqueeze(1), maxq


def to_grid(x, scale, zero, maxq):
    return scale * (torch.clamp(torch.round(x / scale) + zero, 0, maxq) - zero)


def rtn(w, bits, group=None):
    """Round every weight of `w` (rows x columns) to the nearest grid point."""
    if group is None:
        return to_grid(w, *grid_params(w, bits))
    q = torch.empty_like(w)
    for c in range(0, w.shape[1], group):
        block = w[:, c:c + group]
        q[:, c:c + group] = to_grid(block, *grid_params(block, bits))
    return q


def gptq(w, hessian, bits, group=None, blocksize=128, percdamp=0.01):
    """Quantize `w` column by column, moving each rounding error onto the
    columns not yet quantized so that the layer output changes least.

    `hessian` is the sum of x xᵀ over the calibration inputs x of the layer.
    Follows `GPTQ.fasterquant` of the reference code, in float64.
    """
    if group is not None and group % blocksize:
        raise ValueError("the group size must be a multiple of the block size")
    w = w.double().clone()
    h = hessian.double().clone()
    columns = w.shape[1]

    if group is None:
        scale, zero, maxq = grid_params(w, bits)

    dead = torch.diag(h) == 0
    h[dead, dead] = 1
    w[:, dead] = 0

    idx = torch.arange(columns, device=w.device)
    h[idx, idx] += percdamp * torch.mean(torch.diag(h))
    h = torch.linalg.cholesky(h)
    h = torch.cholesky_inverse(h)
    hinv = torch.linalg.cholesky(h, upper=True)

    q = torch.zeros_like(w)
    for i1 in range(0, columns, blocksize):
        i2 = min(i1 + blocksize, columns)
        w1 = w[:, i1:i2].clone()
        q1 = torch.zeros_like(w1)
        err1 = torch.zeros_like(w1)
        hinv1 = hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = w1[:, i]
            d = hinv1[i, i]
            if group is not None and (i1 + i) % group == 0:
                scale, zero, maxq = grid_params(w[:, i1:i1 + group], bits)
            qcol = to_grid(col.unsqueeze(1), scale, zero, maxq).flatten()
            q1[:, i] = qcol
            e = (col - qcol) / d
            w1[:, i:] -= e.unsqueeze(1).matmul(hinv1[i, i:].unsqueeze(0))
            err1[:, i] = e
        q[:, i1:i2] = q1
        w[:, i2:] -= err1.matmul(hinv[i1:i2, i2:])
    return q


def output_error(w, q, hessian):
    """Squared change of the layer output on the calibration inputs, as a
    share of the squared output: tr(D H Dᵀ) / tr(W H Wᵀ) with D = W - Q."""
    w, q, h = w.double(), q.double(), hessian.double()
    d = w - q
    return (torch.sum(d.matmul(h) * d) / torch.sum(w.matmul(h) * w)).item()


# --------------------------------------------------------------------- layers

def _kind(name):
    if ".SelfAttention." in name or ".EncDecAttention." in name:
        return "attention"
    if ".DenseReluDense." in name:
        return "ffn"
    raise ValueError(f"unclassified linear layer {name}")


def block_layers(model, part="all"):
    """Named linear layers of the encoder and decoder blocks chosen by `part`."""
    if part not in PARTS:
        raise ValueError(f"unknown part {part!r}")
    chosen = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        stack = name.split(".")[0]
        if stack not in ("encoder", "decoder"):
            if name != "lm_head":
                raise ValueError(f"unexpected linear layer {name}")
            continue
        kind = _kind(name)
        if part in ("all", stack, kind):
            chosen.append((name, module))
    return chosen


def _relative_error(w, q):
    return (torch.linalg.norm((w - q).double()) / torch.linalg.norm(w.double())).item()


def _grids(rows, columns, group):
    return rows * (1 if group is None else -(-columns // group))


def _calibration_hessians(model, layers, batches):
    """Sum of x xᵀ over the inputs x that each layer sees on `batches`."""
    hessians = {name: torch.zeros(m.in_features, m.in_features,
                                  device=m.weight.device, dtype=torch.float64)
                for name, m in layers}

    def hook(name):
        def add(_module, inputs):
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).double()
            hessians[name] += x.t().matmul(x)
        return add

    handles = [m.register_forward_pre_hook(hook(name)) for name, m in layers]
    try:
        with torch.no_grad():
            for batch in batches:
                model(**batch)
    finally:
        for handle in handles:
            handle.remove()
    return hessians


def apply(model, setting, batches=None):
    """Quantize `model` in place and return a report.

    `batches` are calibration inputs for GPTQ: dictionaries with `input_ids`,
    `attention_mask` and `labels`, each holding one unpadded sentence pair.
    GPTQ quantizes one block at a time, encoder first, and collects each
    block's inputs from the model with the earlier blocks already quantized.
    """
    report = {"setting": setting.name, "layers": []}
    if setting.method == "fp32":
        return _finish(model, report)

    def record(name, w, q, group, extra=None):
        row = {"name": name, "shape": list(w.shape), "bits": setting.bits,
               "grids": _grids(w.shape[0], w.shape[1], group),
               "weight_error": _relative_error(w, q)}
        row.update(extra or {})
        report["layers"].append(row)

    layers = block_layers(model, setting.part)
    if setting.method == "rtn":
        for name, module in layers:
            w = module.weight.data
            q = rtn(w.float(), setting.bits, setting.group).to(w.dtype)
            record(name, w, q, setting.group)
            module.weight.data = q
    else:
        if not batches:
            raise ValueError("GPTQ needs calibration batches")
        blocks = sorted({".".join(name.split(".")[:3]) for name, _ in layers},
                        key=lambda b: (b.split(".")[0] != "encoder", int(b.split(".")[2])))
        for block in blocks:
            members = [(n, m) for n, m in layers if n.startswith(block + ".")]
            hessians = _calibration_hessians(model, members, batches)
            for name, module in members:
                w = module.weight.data
                h = hessians.pop(name)
                q = gptq(w, h, setting.bits, setting.group)
                nearest = rtn(w.float(), setting.bits, setting.group)
                record(name, w, q.to(w.dtype), setting.group, {
                    "output_error": output_error(w, q, h),
                    "output_error_rtn": output_error(w, nearest, h),
                })
                module.weight.data = q.to(w.dtype)

    if setting.embeddings:
        seen = set()
        for name in ("shared", "lm_head"):
            module = getattr(model, name)
            if id(module.weight) in seen:
                continue
            seen.add(id(module.weight))
            w = module.weight.data
            q = rtn(w.float(), setting.bits, setting.group).to(w.dtype)
            record(name, w, q, setting.group)
            module.weight.data = q
    return _finish(model, report)


def _finish(model, report):
    """Add parameter counts and the storage size of the quantized model."""
    total = sum(p.numel() for p in model.parameters())
    quantized = sum(r["shape"][0] * r["shape"][1] for r in report["layers"])
    bits = sum(r["shape"][0] * r["shape"][1] * r["bits"] + r["grids"] * GRID_OVERHEAD_BITS
               for r in report["layers"])
    bits += (total - quantized) * 32
    report.update(parameters=total, quantized_parameters=quantized,
                  size_mb=bits / 8 / 1e6, fp32_size_mb=total * 4 / 1e6)
    return report
