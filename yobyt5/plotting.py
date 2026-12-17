"""Shared style of the paper figures.

Figures are drawn at their printed size for the ACL two-column template, so
that the text in them is not rescaled, and are saved as vector PDF for the
paper and as PNG for viewing.
"""

import matplotlib.pyplot as plt

from yobyt5.data import REPO

FIGURES = REPO / "figures"
COLUMN_WIDTH = 3.03  # inches, 7.7 cm
PAGE_WIDTH = 6.30    # inches, 16 cm
BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#555555"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
    "pdf.fonttype": 42,
    "savefig.dpi": 600,
})


def tidy(ax, hidden=("top", "right")):
    ax.grid(True, linestyle=":", color="#b0b0b0")
    ax.set_axisbelow(True)
    for side in hidden:
        ax.spines[side].set_visible(False)


def save(fig, stem):
    FIGURES.mkdir(exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(FIGURES / f"{stem}{suffix}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote {FIGURES / stem}.pdf and .png")
