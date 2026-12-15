"""Draw evidence/style_options.png: E10 scaling in the two candidate house styles (decision D4).

Usage (any directory):  python docs/review/bayesbreak/step01/evidence/style_options.py
Reads results/confirmatory/E10_scaling/bece422c9d90093f/metrics.json; writes style_options.png
beside this script. Plain matplotlib; Computer Modern via the cmr10 font shipped with matplotlib.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedFormatter, FixedLocator, LogLocator, NullFormatter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
SRC = ROOT / "results/confirmatory/E10_scaling/bece422c9d90093f/metrics.json"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
})

cells = json.loads(SRC.read_text())["cells"]
rows = sorted(((c["n"], c["k_max"], c["end_to_end_median_s"], c["peak_memory_mb"]) for c in cells),
              key=lambda r: (r[1], r[0]))
ns = np.array(sorted({r[0] for r in rows}), float)
kms = sorted({r[1] for r in rows})
t = {k: np.array([r[2] for r in rows if r[1] == k]) for k in kms}
mem = np.array([r[3] for r in rows if r[1] == kms[0]])

PAL_A = {5: "steelblue", 10: "forestgreen", 20: "goldenrod"}
RAMP_B = {5: "#9DC3E6", 10: "#4A86C5", 20: "#1F3F66"}


def n_ticks(ax):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(ns))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{int(v)}" for v in ns]))
    ax.xaxis.set_minor_formatter(NullFormatter())


def guide(ax, y0, **kw):
    ax.plot(ns, y0 * (ns / ns[0]) ** 2, **kw)


def frame(ax, width, minor):
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("black"); s.set_linewidth(width)
    ax.tick_params(which="both", direction="in", top=True, right=True, color="black", labelcolor="black")
    ax.tick_params(which="major", length=3.5 if width > 0.6 else 3.0, width=width)
    ax.tick_params(which="minor", length=1.6 if minor else 0, width=0.4)


fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.0), gridspec_kw=dict(hspace=0.55, wspace=0.34))

ax = axes[0, 0]
for k in kms:
    ax.plot(ns, t[k], "-o", color=PAL_A[k], lw=1.2, ms=3.5, label=rf"$k_{{\max}}={k}$")
guide(ax, t[20][0], color="black", lw=0.8, ls="--", label=r"$\propto n^2$")
ax.set_yscale("log"); n_ticks(ax); ax.set_ylim(0.025, 2000)
ax.set_xlabel(r"sequence length $n$"); ax.set_ylabel("median wall time (s)")
ax.legend(loc="upper left", handlelength=1.8, ncol=2, columnspacing=1.0)
frame(ax, 0.8, False)

ax = axes[0, 1]
ax.plot(ns, mem, "-o", color="steelblue", lw=1.2, ms=3.5, label=r"all $k_{\max}$")
guide(ax, mem[0], color="black", lw=0.8, ls="--", label=r"$\propto n^2$")
ax.set_yscale("log"); n_ticks(ax)
ax.set_xlabel(r"sequence length $n$"); ax.set_ylabel("peak memory (MB)")
ax.legend(loc="upper left", handlelength=1.8)
frame(ax, 0.8, False)

ax = axes[1, 0]
for k in kms:
    ax.plot(ns, t[k], "-", color=RAMP_B[k], lw=1.1, zorder=3)
    ax.plot(ns, t[k], "o", ms=3.2, mfc="white", mec=RAMP_B[k], mew=0.9, zorder=4)
    ax.annotate(rf"$k_{{\max}}={k}$", (ns[-1], t[k][-1]), xytext=(5, 0), textcoords="offset points",
                va="center", fontsize=7, color=RAMP_B[k] if k != 5 else "#5B8DB8")
guide(ax, t[20][0], color="0.55", lw=0.6, ls=(0, (4, 2)), zorder=2)
ax.annotate(r"$\propto n^2$", (ns[2], t[20][0] * (ns[2] / ns[0]) ** 2), xytext=(-4, 4),
            textcoords="offset points", ha="right", fontsize=7, color="0.35")
ax.set_yscale("log"); n_ticks(ax)
ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
ax.set_xlim(ns[0] / 1.15, ns[-1] * 2.6)
ax.set_xlabel(r"sequence length $n$"); ax.set_ylabel("median wall time (s)")
frame(ax, 0.5, True)

ax = axes[1, 1]
ax.plot(ns, mem, "-", color="black", lw=1.1, zorder=3)
ax.plot(ns, mem, "o", ms=3.2, mfc="white", mec="black", mew=0.9, zorder=4)
guide(ax, mem[0], color="0.55", lw=0.6, ls=(0, (4, 2)), zorder=2)
ax.annotate(r"identical for all $k_{\max}$", (ns[1], mem[1]), xytext=(6, -10), textcoords="offset points",
            fontsize=7, color="0.25")
ax.annotate(r"$\propto n^2$", (ns[3], mem[0] * (ns[3] / ns[0]) ** 2), xytext=(-4, 4),
            textcoords="offset points", ha="right", fontsize=7, color="0.35")
ax.set_yscale("log"); n_ticks(ax)
ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
ax.set_xlabel(r"sequence length $n$"); ax.set_ylabel("peak memory (MB)")
frame(ax, 0.5, True)

for ax, letter in zip(axes.flat, "abcd"):
    ax.text(-0.2, 1.04, rf"$\mathbf{{{letter}}}$", transform=ax.transAxes, fontsize=10, ha="left", va="bottom")
fig.text(0.0, 0.985, "Option A: full black box, palette by category, legend", fontsize=9, ha="left", va="top")
fig.text(0.0, 0.495, "Option B: full black box, fine rules, ordered ramp, direct labels", fontsize=9,
         ha="left", va="top")
fig.savefig(HERE / "style_options.png")
