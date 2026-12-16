"""Shared style and paths for the social-media figures and GIFs.

The figures are drawn from the paper's extracted figure data
(``docs/manuscripts/bayesbreak-paper/shared/figures/data/*.json``); nothing in
this directory computes or changes a reported number. The GIFs that refit
synthetic data (refit as observations arrive, pooling) are illustrations, not
results.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import _paths  # noqa: E402

ROOT = _paths.ROOT
SRC = _paths.SRC
FIG_DATA = _paths.FIG_DATA
DEFAULT_OUT = ROOT / "build" / "social"
ARXIV = "arXiv:2603.14681"


def _release() -> str:
    text = (SRC / "bayesbreak" / "_version.py").read_text()
    match = re.search(r'__version__\s*=\s*"([^"]+)"', text)
    return match.group(1) if match else "unknown"


FOOT = f"BayesBreak {_release()}, {ARXIV}"

STEEL, FOREST, CRIMSON, GOLD, BLACK = "#4682B4", "#228B22", "#DC143C", "#DAA520", "#000000"
LIGHT = "#9DC3E6"
GREY = "0.45"
W, H = 8.0, 4.5  # inches; 16:9

BASE_RC = {
    "font.family": "serif",
    "font.serif": ["cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "font.size": 14,
    "axes.labelsize": 14,
    "xtick.labelsize": 12.5,
    "ytick.labelsize": 12.5,
    "legend.fontsize": 12.5,
    "legend.frameon": False,
    "legend.handlelength": 1.5,
    "axes.linewidth": 1.0,
    "axes.edgecolor": "black",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 5,
    "ytick.major.size": 5,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
}


def apply_style(extra: dict | None = None) -> None:
    """Set the shared rcParams (cmr10 renders "|" as a dash: avoid it in text)."""
    plt.rcParams.update(BASE_RC)
    if extra:
        plt.rcParams.update(extra)


def canvas(title: str, h: float = H):
    """A 16:9 (or taller) figure with a left-aligned title and the release footer."""
    fig = plt.figure(figsize=(W, h))
    fig.text(0.02, 0.975, title, ha="left", va="top", fontsize=17)
    fig.text(0.985, 0.012, FOOT, ha="right", va="bottom", fontsize=10, color=GREY)
    return fig
