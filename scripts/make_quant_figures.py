"""Draw the quantization figures of the paper from results/quant/scores.json and lengths.json.

    python scripts/analyze_quant.py
    python scripts/make_quant_figures.py

quantization-curves: DER and AWR of Yo-ByT5 and mT5-base against bit width.
fidelity-by-length: BTCR of each model by input length, at full precision,
4-bit RTN, 3-bit GPTQ and 3-bit RTN.

A GPTQ point is the mean over the calibration samples of that bit width
(the settings gptqN, gptqN-s1 and gptqN-s2). Its bar spans the lowest and
the highest sample.
"""

import json

import matplotlib.pyplot as plt
import numpy as np

from yobyt5.data import RESULTS, SYSTEMS
from yobyt5.plotting import BLUE, COLUMN_WIDTH, GREY, ORANGE, PAGE_WIDTH, save, tidy

BITS = [8, 6, 4, 3, 2]
POSITION = {32: 0, 8: 1, 6: 2, 4: 3, 3: 4, 2: 5}
SAMPLES = ["", "-s1", "-s2"]
MODELS = [("yo-byt5", BLUE), ("mt5-base", ORANGE)]
PANELS = [("DER", "DER (%)"), ("AWR", "AWR")]
# setting, label, colour, marker, line style
LENGTH_RUNS = [("fp32", "fp32", GREY, "o", "-"), ("rtn4", "4 bits, RTN", BLUE, "^", "-"),
               ("gptq3", "3 bits, GPTQ", BLUE, "s", "--"), ("rtn3", "3 bits, RTN", ORANGE, "D", "-")]


def rtn_curve(scores, system, metric):
    xs, ys = [POSITION[32]], [scores[f"{system}.fp32"][metric]]
    for bits in BITS:
        run = scores.get(f"{system}.rtn{bits}")
        if run:
            xs.append(POSITION[bits])
            ys.append(run[metric])
    return xs, ys


def gptq_curve(scores, system, metric):
    """Mean, and distance to the lowest and highest sample, at each bit width."""
    xs, mean, below, above = [], [], [], []
    for bits in BITS:
        values = [scores[k][metric] for k in (f"{system}.gptq{bits}{s}" for s in SAMPLES)
                  if k in scores]
        if values:
            m = float(np.mean(values))
            xs.append(POSITION[bits])
            mean.append(m)
            below.append(m - min(values))
            above.append(max(values) - m)
    return xs, mean, [below, above]


def quantization_curves(scores):
    fig, axes = plt.subplots(2, 1, figsize=(COLUMN_WIDTH, 4.1), sharex=True)
    for ax, (metric, label) in zip(axes, PANELS):
        for system, colour in MODELS:
            name = SYSTEMS[system][0]
            ax.plot(*rtn_curve(scores, system, metric), marker="o", color=colour,
                    label=f"{name}, RTN")
            xs, mean, spread = gptq_curve(scores, system, metric)
            ax.errorbar(xs, mean, yerr=spread, marker="s", linestyle="--", color=colour,
                        markerfacecolor="white", capsize=2, elinewidth=0.8,
                        label=f"{name}, GPTQ")
        if metric == "AWR":
            ax.set_yscale("symlog", linthresh=1)
            ax.set_ylim(0, 1000)
        else:
            ax.set_ylim(0, 105)
        ax.set_xticks(list(POSITION.values()))
        ax.set_xticklabels(["fp32", "8", "6", "4", "3", "2"])
        ax.set_ylabel(label)
        tidy(ax)
    axes[0].legend(frameon=False, loc="upper left", handlelength=2.6)
    axes[1].set_xlabel("Bits per weight in the encoder and decoder blocks")
    fig.align_ylabels(axes)
    fig.tight_layout(h_pad=0.8)
    save(fig, "quantization-curves")


def band_values(lengths, system, setting):
    """BTCR per length band; a GPTQ setting is averaged over its calibration samples."""
    names = [setting + s for s in SAMPLES] if setting.startswith("gptq") else [setting]
    runs = [lengths[f"{system}.{n}"] for n in names if f"{system}.{n}" in lengths]
    bands = [b["band"] for b in runs[0]]
    return bands, np.mean([[b["BTCR"] for b in run] for run in runs], axis=0)


def fidelity_by_length(lengths):
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH, 2.3))
    for ax, (system, _) in zip(axes, MODELS):
        for setting, label, colour, marker, style in LENGTH_RUNS:
            ax.plot(*band_values(lengths, system, setting), marker=marker, linestyle=style,
                    color=colour, markerfacecolor="white" if style == "--" else colour, label=label)
        ax.set_title(SYSTEMS[system][0])
        ax.set_xlabel("Input sentence length (characters)")
        tidy(ax)
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel("BTCR (%)")
    axes[0].legend(frameon=False, loc="upper left", handlelength=2.6)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fidelity-by-length")


def main():
    with open(RESULTS / "quant" / "scores.json", encoding="utf-8") as fh:
        quantization_curves(json.load(fh))
    with open(RESULTS / "quant" / "lengths.json", encoding="utf-8") as fh:
        fidelity_by_length(json.load(fh))


if __name__ == "__main__":
    main()
