"""House figure style for the BayesBreak paper and book (decision D4, Option B).

* Full box: all four spines black, 0.5 pt; ticks inward on all four sides
  (major 3.0 pt at 0.5 pt, minor 1.6 pt at 0.4 pt); black tick labels; no grid.
* Colour: an ordered variable takes a light-to-dark steelblue ramp
  (:func:`ramp`); unordered categories take steelblue, forestgreen, black,
  crimson and goldenrod (:data:`CAT`). Crimson marks truth.
* Series are named by direct labels in the series colour (:func:`direct_labels`);
  a frameless legend only where labels would collide.
* Summary series: 1.1 pt lines with open markers (white fill, coloured edge).
  Reference guides (diagonal, zero, ``n^2``): grey 0.55, 0.6 pt, dashed,
  labelled inline in grey (:func:`guide`).
* Type: Computer Modern (cmr10, mathtext cm); 8 pt labels, 7 pt ticks and
  annotations at final size; bold lower-case panel letters outside the
  top-left corner (:func:`panel_label`).
* Sizes: ``FULL_W`` and ``HALF_W`` are the paper text width and half of it, in
  inches; figures are drawn at final size and saved as vector PDF.

This module imports only matplotlib and numpy.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402

# Paper text width in inches: letter paper less 2 x 31 mm margins (saim-paper.cls, one column).
FULL_W = 6.05
HALF_W = 2.95

CAT = {
    "steelblue": "#4682B4",
    "forestgreen": "#228B22",
    "black": "#000000",
    "crimson": "#DC143C",
    "goldenrod": "#DAA520",
}
TRUTH = CAT["crimson"]
GUIDE = "0.55"
GUIDE_TEXT = "0.35"
RAMP_STOPS = ("#9DC3E6", "#4A86C5", "#1F3F66")
_RAMP = LinearSegmentedColormap.from_list("bb_ramp", RAMP_STOPS)
SEQ_CMAP = LinearSegmentedColormap.from_list("bb_seq", ("#FFFFFF", "#DCE9F5", "#9DC3E6", "#4A86C5", "#1F3F66"))

LINE_W = 1.1
MARK_S = 3.2


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.5,
        "axes.edgecolor": "black",
        "axes.labelcolor": "black",
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.grid": False,
        "axes.prop_cycle": matplotlib.cycler(color=list(CAT.values())),
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.size": 1.6,
        "ytick.minor.size": 1.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.color": "black",
        "ytick.color": "black",
        "lines.linewidth": LINE_W,
        "lines.markersize": MARK_S,
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 150,
    })


def ramp(n_levels: int) -> list:
    """``n_levels`` colours from light to dark steelblue."""
    if n_levels == 1:
        return [RAMP_STOPS[1]]
    return [_RAMP(v) for v in np.linspace(0.0, 1.0, n_levels)]


def label_colour(colour) -> tuple:
    """Darker shade of a pale series colour for text (contrast on white)."""
    r, g, b = to_rgb(colour)
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    if lum > 0.55:
        f = 0.55 / lum
        return (r * f, g * f, b * f)
    return (r, g, b)


def summary_line(ax, x, y, colour, *, marker="o", label=None, zorder=3, ls="-"):
    ax.plot(x, y, ls, color=colour, lw=LINE_W, zorder=zorder, label=label)
    if marker:
        ax.plot(x, y, marker, ms=MARK_S, mfc="white", mec=colour, mew=0.9, zorder=zorder + 1, ls="none")


def direct_labels(ax, xs: Sequence, ys: Sequence, labels: Sequence[str], colours: Sequence,
                  *, dx: float = 4.0, min_sep_pt: float = 7.5, fontsize: float = 7) -> None:
    """Label series at their right ends, nudging labels apart vertically."""
    pts = []
    for x, y, lab, c in zip(xs, ys, labels, colours):
        disp = ax.transData.transform((x, y))
        pts.append([disp[1], x, y, lab, c])
    pts.sort(key=lambda p: p[0])
    fig_dpi = ax.figure.dpi
    sep = min_sep_pt * fig_dpi / 72.0
    for i in range(1, len(pts)):
        if pts[i][0] - pts[i - 1][0] < sep:
            pts[i][0] = pts[i - 1][0] + sep
    for ydisp, x, y, lab, c in pts:
        orig = ax.transData.transform((x, y))[1]
        ax.annotate(lab, (x, y), xytext=(dx, (ydisp - orig) * 72.0 / fig_dpi), textcoords="offset points",
                    va="center", ha="left", fontsize=fontsize, color=label_colour(c), annotation_clip=False)


def guide(ax, x, y, *, text: str | None = None, at: int | None = None, offset=(-3, 3), ha="right") -> None:
    ax.plot(x, y, color=GUIDE, lw=0.6, ls=(0, (4, 2)), zorder=1)
    if text is not None:
        i = len(x) // 2 if at is None else at
        ax.annotate(text, (x[i], y[i]), xytext=offset, textcoords="offset points", ha=ha,
                    fontsize=7, color=GUIDE_TEXT)


def hline_guide(ax, y: float, **kw) -> None:
    ax.axhline(y, color=GUIDE, lw=0.6, ls=(0, (4, 2)), zorder=1, **kw)


def vline_guide(ax, x: float, **kw) -> None:
    ax.axvline(x, color=GUIDE, lw=0.6, ls=(0, (4, 2)), zorder=1, **kw)


def panel_label(ax, letter: str, *, dx: float = -0.13, dy: float = 1.02) -> None:
    ax.text(dx, dy, rf"$\mathbf{{{letter}}}$", transform=ax.transAxes, fontsize=9, ha="left", va="bottom")


def rug(ax, positions, *, y0=0.0, height=0.04, colour="black", lw=0.5) -> None:
    trans = ax.get_xaxis_transform()
    for p in positions:
        ax.plot([p, p], [y0, y0 + height], color=colour, lw=lw, transform=trans, clip_on=False)


def band(ax, x, lo, hi, colour, alpha=0.2, step=False) -> None:
    if step:
        ax.fill_between(x, lo, hi, color=colour, alpha=alpha, lw=0, step="mid")
    else:
        ax.fill_between(x, lo, hi, color=colour, alpha=alpha, lw=0)


def save(fig, out_dir: Path, name: str) -> list[Path]:
    """Save ``name.pdf`` (manuscript) and ``name.png`` (website preview)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = out_dir / f"{name}.{ext}"
        meta = {"CreationDate": None, "ModDate": None} if ext == "pdf" else None
        fig.savefig(p, metadata=meta) if meta else fig.savefig(p, dpi=200)
        paths.append(p)
    plt.close(fig)
    return paths


# Backward-compatible aliases used by older scripts.
setup_style = apply_style
add_panel_label = panel_label
