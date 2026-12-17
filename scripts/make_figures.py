"""Draw the error typology figure of the paper from results/scores.json.

    python scripts/score.py --yad path/to/YAD
    python scripts/make_figures.py

Each bar splits the wrong words of one system (greedy decoding, corrected
test set) into mark errors and text-altering errors.
"""

import json

import matplotlib.pyplot as plt
import numpy as np

from yobyt5.data import RESULTS, SYSTEMS
from yobyt5.plotting import PAGE_WIDTH, save, tidy

CLASSES = [("tone_only", "Tone only", "#08519c"),
           ("underdot_only", "Underdot only", "#4292c6"),
           ("mixed", "Mixed marks", "#9ecae1"),
           ("lexical", "Lexical substitution", "#e6550d"),
           ("deletion", "Deletion", "#fd8d3c"),
           ("insertion", "Insertion", "#fdd0a2")]
ORDER = ["yo-byt5", "mt5-base", "omowe-t5-all-und", "byt5-small-menyo",
         "omowe-t5-menyo", "mt5-small-menyo"]


def error_typology(scores):
    fig, ax = plt.subplots(figsize=(PAGE_WIDTH, 2.3))
    y = np.arange(len(ORDER))[::-1]
    left = np.zeros(len(ORDER))
    for key, name, colour in CLASSES:
        part = np.array([scores[n]["typology"].get(key, 0.0) for n in ORDER])
        ax.barh(y, part, height=0.62, left=left, color=colour, label=name,
                edgecolor="white", linewidth=0.5)
        left += part
    ax.set_yticks(y)
    ax.set_yticklabels([SYSTEMS[n][0] for n in ORDER])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of wrong words (%)")
    tidy(ax, hidden=("top", "right", "left"))
    ax.yaxis.grid(False)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01),
              frameon=False, columnspacing=1.2, handlelength=1.4)
    save(fig, "error-typology")


def main():
    with open(RESULTS / "scores.json", encoding="utf-8") as fh:
        error_typology(json.load(fh))


if __name__ == "__main__":
    main()
