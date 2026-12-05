"""One consistent chart style for every figure in the project.

Colors follow a color-blind-checked categorical palette. Each model keeps
the same color and line style in every figure, so readers learn the code
once. Line styles are a second channel besides color.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

from .config import FIG_DIR

# Text and structure inks
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"

# Categorical slots (fixed order)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")

# Sequential blue ramp (light -> dark) and diverging blue <-> red
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING = ["#1757ac", "#519ced", "#b6d5f8", "#efefef", "#f9c0b8", "#ef7b72", "#c22f30"]

MODEL_STYLE = {          # color + line style: two channels, so no model is identified by color alone
    "WoE scorecard": {"color": BLUE, "ls": "-"},
    "XGBoost": {"color": RED, "ls": "--"},
    "Neural network": {"color": AQUA, "ls": "-."},
    "Logit L2 (32)": {"color": YELLOW, "ls": (0, (6, 1.5, 1, 1.5, 1, 1.5))},
    "Logit (raw)": {"color": "#8c8c8c", "ls": ":"},      # weakest benchmark drawn as a gray reference
}
CLASS_COLORS = {0: BLUE, 1: ORANGE}           # non-default, default
CLASS_NAMES = {0: "Non-default", 1: "Default"}


def set_style() -> None:
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 10, "axes.labelcolor": INK, "axes.edgecolor": INK_2,
        "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "xtick.color": INK_2, "ytick.color": INK_2,
        "text.color": INK, "legend.frameon": False, "legend.fontsize": 9,
        "lines.linewidth": 2.0, "figure.facecolor": "white",
    })


def save(fig, name: str) -> None:
    """Save to reports/figures/<name>.png and keep the figure open for display."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png")


def titled(ax, title: str, sub: str | None = None) -> None:
    """Bold left-aligned title with an optional gray one-line subtitle."""
    ax.set_title(title, pad=22 if sub else 8)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, color=INK_2, fontsize=9,
                va="bottom", ha="left")
