"""Frames and GIFs for posts on X, in the style of the social figures.

1. ``gif1_refit.gif``: BayesBreak refitted exactly as a simulated sequence of
   200 observations arrives, five at a time.
2. ``gif2_pooling.gif``: simulated sequences that share three changepoints,
   pooled under one partition as they are added (1 to 16).
3. ``gif3_methylation.gif``: a 180-CpG window slid along the CpG methylation
   data, Binomial against beta-binomial, from the stored fits behind the
   paper's methylation figure (``shared/figures/data/fig_methylation.json``).

GIFs 1 and 2 refit synthetic data with fixed seeds and are illustrations, not
reported results. Frames go to ``<out>/frames<k>/``; the GIFs are encoded
with ffmpeg (skipped, with a message, when ffmpeg is not on the path).

Usage (from the repository root)::

    python scripts/social/make_gifs.py            # all three
    python scripts/social/make_gifs.py 3          # the methylation GIF only
    python scripts/social/make_gifs.py --out build/social --no-encode
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _social_style import (
    CRIMSON,
    DEFAULT_OUT,
    FIG_DATA,
    FOREST,
    GOLD,
    GREY,
    LIGHT,
    SRC,
    STEEL,
    apply_style,
    canvas,
)
from matplotlib.gridspec import GridSpec

sys.path.insert(0, str(SRC))  # the repository's bayesbreak, for GIFs 1 and 2

DPI = 150  # 1200 x 675 frames
OUT = DEFAULT_OUT
FIGDATA = FIG_DATA

apply_style()


def gif_arrival():
    from bayesbreak import BayesBreakGaussian

    rng = np.random.default_rng(3)
    mu = np.r_[np.zeros(50), np.full(40, 1.2), np.full(60, -0.4), np.full(50, 0.8)]
    y = mu + rng.normal(0, 0.5, mu.size)
    N = y.size
    true_b = [50, 90, 150]
    ns = list(range(15, N + 1, 5))
    d = OUT / "frames1"
    d.mkdir(parents=True, exist_ok=True)
    for i, n in enumerate(ns):
        est = BayesBreakGaussian(k_max=8, regression_curve="mix_k").fit(
            np.arange(n).reshape(-1, 1), y[:n]
        )
        fig = canvas(f"Exact posterior, refitted after {n} observations")
        gs = GridSpec(
            2,
            2,
            figure=fig,
            width_ratios=[4.3, 1],
            height_ratios=[2.1, 1],
            left=0.08,
            right=0.9,
            top=0.76,
            bottom=0.16,
            wspace=0.08,
            hspace=0.1,
        )
        ax = fig.add_subplot(gs[0, 0])
        axb = fig.add_subplot(gs[1, 0], sharex=ax)
        axk = fig.add_subplot(gs[:, 1])
        x = np.arange(n)
        m, s = est.bayes_curve_mean_, est.bayes_curve_sd_
        ax.scatter(np.arange(N), y, s=9, color="0.88", lw=0, zorder=1)
        ax.scatter(x, y[:n], s=9, color="0.4", lw=0, zorder=2)
        ax.fill_between(x, m - 2 * s, m + 2 * s, color=FOREST, alpha=0.18, lw=0, zorder=3)
        ax.plot(x, m, color=FOREST, lw=1.8, ls="--", zorder=4, label=r"posterior mean $\pm 2$ sd")
        ax.step(
            x,
            est.map_curve_,
            where="post",
            color=STEEL,
            lw=2.2,
            zorder=5,
            label=f"joint MAP, $\\hat k={est.k_map_}$",
        )
        ax.set_xlim(-2, N + 1)
        ax.set_ylim(-1.9, 2.4)
        ax.set_ylabel(r"$y$")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2, columnspacing=1.5)
        plt.setp(ax.get_xticklabels(), visible=False)
        axb.vlines(np.arange(1, n) - 0.5, 0, est.boundary_marginals_mixed_, color=STEEL, lw=1.6)
        for b in true_b:
            axb.plot(b - 0.5, 1.12, "v", color=CRIMSON, ms=8, clip_on=False)
        axb.set_ylim(0, 1)
        axb.set_yticks([0, 0.5, 1])
        axb.set_ylabel("P(boundary)", fontsize=12.5)
        axb.set_xlabel("observation index")
        pk = est.k_posterior_
        ks = np.arange(1, pk.size + 1)
        axk.bar(ks, pk, color=[STEEL if k == est.k_map_ else LIGHT for k in ks], width=0.75)
        axk.set_xlim(0.3, 8.7)
        axk.set_ylim(0, 1)
        axk.set_xticks([1, 3, 5, 7])
        axk.yaxis.tick_right()
        axk.yaxis.set_label_position("right")
        axk.set_xlabel(r"segments $k$")
        axk.set_ylabel(r"$p(k\mid y)$")
        fig.text(
            0.02,
            0.885,
            "red triangles: true changes; light grey: observations not yet seen",
            fontsize=11.5,
            color=GREY,
        )
        fig.savefig(d / f"f{i:03d}.png", dpi=DPI, facecolor="white")
        plt.close(fig)
    return len(ns)


# ---------------------------------------------------------------- GIF 2
def gif_pooling():
    from bayesbreak import BayesBreakGaussian, SharedBoundaryReplicatesSegmenter

    rng = np.random.default_rng(11)
    n, S_max, sigma = 180, 16, 1.0
    bounds = [0, 55, 100, 140, n]
    true_b = bounds[1:-1]
    seqs = []
    for _ in range(S_max):
        levels = np.cumsum(np.r_[0, rng.choice([-1, 1], 3) * rng.uniform(0.6, 0.9, 3)])
        mu = np.concatenate(
            [np.full(b - a, lv) for a, b, lv in zip(bounds[:-1], bounds[1:], levels, strict=True)]
        )
        seqs.append(mu + rng.normal(0, sigma, n))
    X = np.arange(n).reshape(-1, 1)
    single = BayesBreakGaussian(k_max=8).fit(X, seqs[0])
    d = OUT / "frames2"
    d.mkdir(parents=True, exist_ok=True)
    for i, S in enumerate(range(1, S_max + 1)):
        pooled = SharedBoundaryReplicatesSegmenter(BayesBreakGaussian(k_max=8)).fit(X, seqs[:S])
        fig = canvas(f"Sequences sharing changepoints, pooled exactly: {S} of {S_max}")
        gs = GridSpec(
            2,
            1,
            figure=fig,
            height_ratios=[1.6, 1],
            left=0.09,
            right=0.98,
            top=0.8,
            bottom=0.16,
            hspace=0.1,
        )
        ax = fig.add_subplot(gs[0])
        axb = fig.add_subplot(gs[1], sharex=ax)
        for s in range(S):
            ax.plot(
                np.arange(n),
                seqs[s] / 4.5 + s,
                color=STEEL if s == S - 1 else "0.65",
                lw=1.0 if s == S - 1 else 0.6,
            )
        for b in true_b:
            ax.axvline(b - 0.5, color=CRIMSON, lw=0.8, ls=":")
        ax.set_ylim(-0.9, S_max + 0.1)
        ax.set_ylabel("sequence")
        ax.set_yticks([0, 5, 10, 15])
        ax.set_yticklabels(["1", "6", "11", "16"])
        plt.setp(ax.get_xticklabels(), visible=False)
        h = np.arange(1, n) - 0.5
        axb.vlines(
            h - 0.2, 0, single.boundary_marginals_, color=GOLD, lw=1.4, label="sequence 1 alone"
        )
        axb.vlines(
            h + 0.2,
            0,
            pooled.boundary_marginals_,
            color=STEEL,
            lw=1.8,
            label=f"{S} pooled" if S > 1 else "1 pooled",
        )
        for b in true_b:
            axb.plot(b - 0.5, 1.12, "v", color=CRIMSON, ms=8, clip_on=False)
        axb.set_ylim(0, 1)
        axb.set_yticks([0, 0.5, 1])
        axb.set_xlim(-1, n)
        axb.set_ylabel(r"$P(\mathrm{boundary}\mid\hat k)$", fontsize=12.5)
        axb.set_xlabel("position")
        fig.text(
            0.02,
            0.885,
            "bars: sequence 1 alone (gold) and all sequences so far pooled (blue); red: shared true changes",
            fontsize=11.5,
            color=GREY,
        )
        fig.savefig(d / f"f{i:03d}.png", dpi=DPI, facecolor="white")
        plt.close(fig)
    return S_max


# ---------------------------------------------------------------- GIF 3
def gif_methylation():
    D = json.loads((FIGDATA / "fig_methylation.json").read_text())
    fr = np.asarray(D["fraction"])
    cov = np.asarray(D["coverage"])
    N = fr.size
    x = np.arange(N)
    fits = [("binomial", "Binomial", STEEL, 1.4), ("betabinomial", "beta-binomial", FOREST, 2.2)]
    kk = {key: len(D[key]["map_boundaries"]) - 1 for key, *_ in fits}
    win, step = 180, 30
    starts = list(range(0, N - win + 1, step))
    if starts[-1] != N - win:
        starts.append(N - win)
    d = OUT / "frames3"
    d.mkdir(parents=True, exist_ok=True)
    for i, a in enumerate(starts):
        b = a + win
        fig = canvas(
            f"CpG methylation: Binomial ({kk['binomial']} segments) vs beta-binomial ({kk['betabinomial']})"
        )
        gs = GridSpec(
            3,
            1,
            figure=fig,
            height_ratios=[0.55, 2.0, 0.9],
            left=0.09,
            right=0.98,
            top=0.8,
            bottom=0.15,
            hspace=0.12,
        )
        ax0 = fig.add_subplot(gs[0])
        ax = fig.add_subplot(gs[1])
        axb = fig.add_subplot(gs[2], sharex=ax)
        # overview of the whole chromosome with the current window
        ax0.scatter(x, fr, s=0.8, color="0.6", lw=0, rasterized=True)
        ax0.step(x, D["betabinomial"]["map_curve"], where="post", color=FOREST, lw=1.0)
        ax0.axvspan(a, b, color=GOLD, alpha=0.3, lw=0)
        ax0.set_xlim(0, N)
        ax0.set_ylim(-0.05, 1.05)
        ax0.set_yticks([])
        ax0.set_xticks([])
        ax0.set_ylabel("all", fontsize=12, rotation=0, ha="right", va="center")
        # window
        xs = x[a:b]
        ax.scatter(
            xs, fr[a:b], s=np.clip(cov[a:b], 2, 80) * 0.6, color="0.55", lw=0, alpha=0.7, zorder=1
        )
        bb = D["betabinomial"]
        m, s = np.asarray(bb["bayes_curve_mean"])[a:b], np.asarray(bb["bayes_curve_sd"])[a:b]
        ax.fill_between(
            xs,
            np.clip(m - 2 * s, 0, 1),
            np.clip(m + 2 * s, 0, 1),
            color=FOREST,
            alpha=0.15,
            lw=0,
            zorder=2,
        )
        for key, lab, c, lw in fits:
            ax.step(
                xs,
                np.asarray(D[key]["map_curve"])[a:b],
                where="post",
                color=c,
                lw=lw,
                zorder=3,
                label=f"{lab} MAP",
            )
        ax.set_xlim(a - 0.5, b - 0.5)
        ax.set_ylim(-0.06, 1.06)
        ax.set_ylabel("methylated\nfraction", fontsize=12.5)
        fig.legend(
            *ax.get_legend_handles_labels(),
            loc="upper right",
            bbox_to_anchor=(0.985, 0.905),
            ncol=2,
            columnspacing=1.6,
            fontsize=12.5,
        )
        fig.text(0.02, 0.885, "gold: window shown below", fontsize=11.5, color=GREY)
        plt.setp(ax.get_xticklabels(), visible=False)
        h = np.arange(a + 1, b) - 0.5
        for key, _lab, c, _lw in fits:
            pb = np.asarray(D[key]["boundary_marginals_mixed"])[a : b - 1]
            axb.vlines(h + (-0.18 if key == "binomial" else 0.18), 0, pb, color=c, lw=1.6)
        axb.set_ylim(0, 1)
        axb.set_yticks([0, 1])
        axb.set_ylabel("P(boundary)", fontsize=12)
        axb.set_xlabel("CpG index, chromosome 21 (point area: read coverage)", fontsize=13)
        fig.savefig(d / f"f{i:03d}.png", dpi=DPI, facecolor="white")
        plt.close(fig)
    return len(starts)


# name, frame function, seconds per frame, seconds on the last frame
GIFS = {
    "1": ("gif1_refit", gif_arrival, 0.2, 3.0),
    "2": ("gif2_pooling", gif_pooling, 0.6, 3.0),
    "3": ("gif3_methylation", gif_methylation, 0.25, 2.0),
}


def encode(frames: Path, target: Path, per: float, last: float, width: int = 1200) -> bool:
    """Encode numbered PNG frames as a looping GIF (one shared palette, 10 fps)."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        print("ffmpeg not found: frames kept in", frames)
        return False
    files = sorted(frames.glob("f*.png"))
    lines = []
    for i, f in enumerate(files):
        lines += [f"file '{f.resolve()}'", f"duration {last if i == len(files) - 1 else per}"]
    lines.append(f"file '{files[-1].resolve()}'")
    listing = frames / "concat.txt"
    listing.write_text("\n".join(lines) + "\n")
    vf = (
        f"fps=10,scale={width}:-1:flags=lanczos,split[a][b];"
        "[a]palettegen=max_colors=160:stats_mode=diff[p];"
        "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
    )
    subprocess.run(
        [
            ffmpeg,
            "-loglevel",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(listing),
            "-vf",
            vf,
            "-loop",
            "0",
            str(target),
        ],
        check=True,
    )
    print("wrote", target)
    return True


def main(argv=None):
    global OUT, FIGDATA
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("which", nargs="*", metavar="k", help="GIFs to make, 1 2 3 (default: all)")
    p.add_argument(
        "--data", type=Path, default=FIGDATA, help="figure-data directory (default: the paper's)"
    )
    p.add_argument("--out", type=Path, default=OUT, help="output directory (default: build/social)")
    p.add_argument("--no-encode", action="store_true", help="write the frames only")
    a = p.parse_args(argv)
    unknown = sorted(set(a.which) - set(GIFS))
    if unknown:
        p.error("unknown GIF(s): " + ", ".join(unknown))
    OUT, FIGDATA = a.out, a.data
    for k, (name, fn, per, last) in GIFS.items():
        if a.which and k not in a.which:
            continue
        frames = OUT / f"frames{k}"
        if frames.exists():
            shutil.rmtree(frames)
        print("gif", k, "frames", fn())
        if not a.no_encode:
            encode(frames, OUT / f"{name}.gif", per, last)


if __name__ == "__main__":
    main()
