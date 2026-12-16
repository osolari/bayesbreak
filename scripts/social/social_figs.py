"""Figures for posts on X, redrawn for phone screens from the paper's figure data.

Each figure reads ``shared/figures/data/<name>.json`` (the same extracted data
the paper's figures are rendered from) and writes ``<out>/<name>.png`` on a
16:9 canvas at 2000 x 1125 pixels: one to three panels, large type, full box,
house colours, and a footer with the release and the arXiv identifier.

Usage (from the repository root)::

    python scripts/social/social_figs.py                 # all figures
    python scripts/social/social_figs.py fig_methylation # selected figures
    python scripts/social/social_figs.py --out build/social/figures --data <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _social_style import (
    BLACK,
    CRIMSON,
    DEFAULT_OUT,
    FIG_DATA,
    FOREST,
    GOLD,
    GREY,
    STEEL,
    apply_style,
    canvas,
)
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

DPI = 250
DATA = FIG_DATA
OUT = DEFAULT_OUT / "figures"

apply_style(
    {
        "xtick.minor.size": 2.5,
        "ytick.minor.size": 2.5,
        "lines.linewidth": 2.0,
        "lines.markersize": 7,
    }
)


def load(name):
    return json.loads((DATA / f"{name}.json").read_text())


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=DPI, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def errdots(ax, y, x, lo, hi, c, filled=True, ms=8, marker="o", lw=1.6):
    ax.hlines(y, lo, hi, color=c, lw=lw, zorder=2)
    ax.plot(x, y, marker, ms=ms, mfc=c if filled else "white", mec=c, mew=1.8, ls="none", zorder=3)


def vline_err(ax, x, y, lo, hi, c, filled=False, ms=7, marker="o"):
    ax.vlines(x, lo, hi, color=c, lw=1.5, zorder=2)
    ax.plot(x, y, marker, ms=ms, mfc=c if filled else "white", mec=c, mew=1.8, ls="none", zorder=3)


# --------------------------------------------------------------- worked example
def gaussian_example():
    d = load("fig_gaussian_example")["data"]
    y = np.asarray(d["y"])
    n = y.size
    x = np.arange(n)
    fig = canvas("One fit: the posterior over segmentations")
    gs = GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[4.3, 1],
        height_ratios=[2.1, 1],
        left=0.09,
        right=0.9,
        top=0.8,
        bottom=0.16,
        wspace=0.08,
        hspace=0.1,
    )
    ax = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[1, 0], sharex=ax)
    axk = fig.add_subplot(gs[:, 1])
    m, s = np.asarray(d["bayes_curve_mean"]), np.asarray(d["bayes_curve_sd"])
    ax.scatter(x, y, s=10, color="0.6", zorder=1, lw=0)
    ax.fill_between(x, m - 2 * s, m + 2 * s, color=FOREST, alpha=0.18, lw=0)
    ax.plot(x, m, color=FOREST, lw=1.8, ls="--", label=r"posterior mean $\pm 2$ sd")
    ax.step(x, d["true_mean"], where="post", color=CRIMSON, lw=1.6, label="truth")
    ax.step(
        x,
        d["map_curve"],
        where="post",
        color=STEEL,
        lw=2.2,
        label=f"joint MAP, $\\hat k={d['k_map']}$",
    )
    ax.set_ylabel(r"$y$")
    ax.set_ylim(-1.25, 1.95)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=3, columnspacing=1.2)
    plt.setp(ax.get_xticklabels(), visible=False)
    pb = np.asarray(d["boundary_marginals_mixed"])
    axb.vlines(np.arange(1, n) - 0.5, 0, pb, color=STEEL, lw=1.6)
    for c in d["true_cuts"]:
        axb.plot(c - 0.5, 1.12, "v", color=CRIMSON, ms=8, clip_on=False)
    axb.set_ylim(0, 1)
    axb.set_yticks([0, 0.5, 1])
    axb.set_xlim(-1, n)
    axb.set_ylabel("P(boundary)", fontsize=12.5)
    axb.set_xlabel("observation index")
    pk = np.asarray(d["k_posterior"])
    ks = np.arange(1, pk.size + 1)
    axk.bar(ks, pk, color=[STEEL if k == d["k_map"] else "#9DC3E6" for k in ks], width=0.75)
    axk.set_xlim(0.3, 8.7)
    axk.set_xticks([1, 3, 5, 7])
    axk.set_ylim(0, 0.65)
    axk.yaxis.tick_right()
    axk.yaxis.set_label_position("right")
    axk.set_xlabel(r"segments $k$")
    axk.set_ylabel(r"$p(k\mid y)$")
    save(fig, "fig_gaussian_example")


# --------------------------------------------------------------- five families
FAM = [
    ("gaussian", "Gaussian"),
    ("poisson", "Poisson"),
    ("binomial", "Binomial"),
    ("negbin", "Negative binomial"),
    ("beta_obs", "Beta response"),
]


def e02():
    rows = load("fig_E02_recovery")["rows"]
    fams = []
    for r in rows:
        if r["family"] not in fams:
            fams.append(r["family"])
    label = dict(FAM)
    fig = canvas("Same recursions, five observation models")
    gs = GridSpec(1, 2, figure=fig, left=0.24, right=0.97, top=0.78, bottom=0.17, wspace=0.08)
    axes = [fig.add_subplot(gs[0, i]) for i in range(2)]
    for j, (key, lab) in enumerate([("f1", r"F1 at $\tau=3$"), ("exact", r"$P(\hat k = k^*)$")]):
        ax = axes[j]
        for i, f in enumerate(fams):
            sub = sorted([r for r in rows if r["family"] == f], key=lambda r: r["value"])
            yy = len(fams) - 1 - i
            for r, filled, dy in zip(sub, (False, True), (0.14, -0.14), strict=True):
                errdots(ax, yy + dy, r[key], r[f"{key}_lo"], r[f"{key}_hi"], STEEL, filled=filled)
        ax.set_xlim(-0.03, 1.05)
        ax.set_xticks([0, 0.5, 1])
        ax.set_ylim(-0.6, len(fams) - 0.4)
        ax.set_yticks(range(len(fams)))
        ax.set_yticklabels([label.get(f, f) for f in reversed(fams)] if j == 0 else [])
        ax.set_xlabel(lab)
    h = [
        Line2D([], [], marker="o", ls="none", mfc="white", mec=STEEL, mew=1.8, ms=8),
        Line2D([], [], marker="o", ls="none", mfc=STEEL, mec=STEEL, ms=8),
    ]
    fig.legend(
        h,
        ["weaker effect", "stronger effect"],
        loc="upper center",
        bbox_to_anchor=(0.6, 0.88),
        ncol=2,
    )
    save(fig, "fig_E02_recovery")


# --------------------------------------------------------------- irregular design
def e03():
    d = load("fig_E03_irregular")["paired"]
    pri = [
        ("gap_hazard", "gap width as hazard", STEEL, "o"),
        ("poisson_gap", "Poisson gap hazard", CRIMSON, "D"),
        ("combined", "hazard + span cohesion", GOLD, "s"),
        ("length_cohesion", "span cohesion only", FOREST, "^"),
    ]
    fig = canvas("Gap-based hazards: a long gap raises the prior odds of a change there")
    gs = GridSpec(1, 2, figure=fig, left=0.15, right=0.97, top=0.7, bottom=0.17, wspace=0.28)
    for j, (tpl, ttl) in enumerate(
        [("[60, 120]", "change at the gap"), ("[60, 180]", "no change at the gap")]
    ):
        ax = fig.add_subplot(gs[0, j])
        for k, (p, _lab, c, mk) in enumerate(pri):
            sub = sorted(
                [
                    r
                    for r in d
                    if r["prior"] == p
                    and r["true_template"] == tpl
                    and r["metric"] == "window_gap_pm3"
                ],
                key=lambda r: float(r["gap"]),
            )
            g = np.array([float(r["gap"]) for r in sub]) * 2 ** ((k - 1.5) * 0.06)
            v = np.array([float(r["mean_difference_vs_uniform"]) for r in sub])
            lo = np.array([float(r["ci_lo"]) for r in sub])
            hi = np.array([float(r["ci_hi"]) for r in sub])
            ax.plot(g, v, color=c, lw=1.8, zorder=2)
            vline_err(ax, g, v, lo, hi, c, marker=mk)
        ax.axhline(0, color=GREY, lw=1, ls="--", zorder=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 16])
        ax.set_xticklabels(["1", "4", "16"])
        ax.minorticks_off()
        ax.set_xlabel(r"gap width $G$")
        ax.set_title(ttl, fontsize=14, loc="left")
        if j == 0:
            ax.set_ylabel(
                "P(boundary within 3 of gap)\nminus its value under\nthe position-uniform prior",
                fontsize=12.5,
            )
    h = [
        Line2D([], [], color=c, marker=mk, mfc="white", mec=c, mew=1.8, lw=1.8)
        for _, _, c, mk in pri
    ]
    fig.legend(
        h,
        [p[1] for p in pri],
        loc="upper center",
        bbox_to_anchor=(0.53, 0.885),
        ncol=2,
        columnspacing=1.5,
    )
    save(fig, "fig_E03_irregular")


# --------------------------------------------------------------- nonconjugate
def e06():
    d = load("fig_E06_nonconjugate")
    meth = [
        ("la", "laplace", "Laplace", STEEL, "o"),
        ("jj", "jj", "Jaakkola-Jordan", GOLD, "s"),
        ("ep", "ep", "expectation propagation", FOREST, "D"),
    ]
    fig = canvas("Approximate segment scores and the error certificate")
    gs = GridSpec(1, 2, figure=fig, left=0.11, right=0.97, top=0.72, bottom=0.17, wspace=0.32)
    ax = fig.add_subplot(gs[0, 0])
    for pre, _, _lab, c, mk in meth:
        sub = sorted(
            [r for r in d["blocks"] if abs(float(r["p"]) - 0.5) < 1e-9], key=lambda r: r["B"]
        )
        B = np.array([r["B"] for r in sub], float)
        # stored as approximation minus reference; plot the shortfall below the reference
        ax.fill_between(
            B,
            [-r[f"{pre}_q90"] for r in sub],
            [-r[f"{pre}_q10"] for r in sub],
            color=c,
            alpha=0.15,
            lw=0,
        )
        ax.plot(
            B, [-r[f"{pre}_median"] for r in sub], color=c, marker=mk, mfc="white", mec=c, mew=1.8
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([4, 16, 64])
    ax.set_xticklabels(["4", "16", "64"])
    ax.set_xlabel("block length")
    ax.set_ylabel("shortfall (nats)")
    ax.set_title("balanced blocks ($p=0.5$)", fontsize=14, loc="left")
    ax2 = fig.add_subplot(gs[0, 1])
    for _, key, _lab, c, mk in meth:
        f = d["fidelity"][key]
        ax2.scatter(
            f["certificate"],
            f["logodds_err"],
            s=26,
            facecolor="white",
            edgecolor=c,
            lw=1.3,
            marker=mk,
        )
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(1e-4, 3)
    ax2.set_ylim(1e-2, 3)
    ax2.set_xlabel(r"certificate $E_{\hat k}$ (nats)")
    ax2.set_ylabel("largest count log-odds error")
    ax2.set_title("100 segmentations", fontsize=14, loc="left")
    ax2.text(
        0.04,
        0.04,
        "pairwise bound held in every\nsequence (errors from quadrature)",
        transform=ax2.transAxes,
        va="bottom",
        fontsize=11.5,
        color=GREY,
    )
    h = [Line2D([], [], color=c, marker=mk, mfc="white", mec=c, mew=1.8) for *_, c, mk in meth]
    fig.legend(
        h,
        [m[2] for m in meth],
        loc="upper center",
        bbox_to_anchor=(0.53, 0.885),
        ncol=3,
        columnspacing=1.2,
    )
    save(fig, "fig_E06_nonconjugate")


# --------------------------------------------------------------- well-log
def welllog():
    d = load("fig_welllog")
    y = np.asarray(d["y"]) / 1e3
    x = np.arange(y.size)
    fig = canvas("Well-log: one noise variance or a variance per segment", h=4.8)
    gs = GridSpec(2, 1, figure=fig, left=0.09, right=0.98, top=0.83, bottom=0.13, hspace=0.25)
    for i, (key, c, lab) in enumerate(
        [("gauss", STEEL, "known common variance"), ("nig", FOREST, "variance per segment")]
    ):
        ax = fig.add_subplot(gs[i])
        ax.scatter(x, y, s=1.2, color="0.55", lw=0, rasterized=True)
        ax.step(x, np.asarray(d[key]["map_curve"]) / 1e3, where="post", color=c, lw=1.6)
        k = len(d[key]["map_boundaries"]) - 1
        ax.set_title(f"{lab}: $\\hat k = {k}$", loc="left", color=c, fontsize=14)
        ax.set_xlim(0, y.size)
        ax.set_ylim(70, 145)
        ax.set_ylabel(r"response ($\times 10^3$)", fontsize=12.5)
        if i == 0:
            plt.setp(ax.get_xticklabels(), visible=False)
        else:
            ax.set_xlabel("observation index")
    save(fig, "fig_welllog")


# --------------------------------------------------------------- calibration
def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def e01():
    d = load("fig_E01_calibration")
    fig = canvas("Calibrated probabilities in simulation (459,600 positions)")
    gs = GridSpec(1, 2, figure=fig, left=0.11, right=0.97, top=0.8, bottom=0.17, wspace=0.25)
    ticks = [1e-3, 1e-2, 0.1, 0.5, 0.9, 0.99, 0.999]
    tl = [r"$10^{-3}$", r"$10^{-2}$", "0.1", "0.5", "0.9", "0.99", "0.999"]
    for j, (key, ttl, ece) in enumerate(
        [
            ("marginal", "boundary at a position", d["ece_marginal"]),
            ("window", "boundary within two positions", d["ece_window"]),
        ]
    ):
        ax = fig.add_subplot(gs[0, j])
        rows = [r for r in d[key] if r["count"] >= 20]
        top = logit(1 - 2e-4)
        xp = logit([r["mean_pred"] for r in rows])
        yp = np.minimum(logit([r["freq"] for r in rows]), top)
        lo = logit([r["lo"] for r in rows])
        hi = np.minimum(logit([r["hi"] for r in rows]), top)
        ax.plot([-10, 10], [-10, 10], color=GREY, lw=1, ls="--")
        ax.vlines(xp, lo, hi, color=STEEL, lw=1.5)
        ax.plot(xp, yp, color=STEEL, lw=1.8)
        one = np.array([r["freq"] >= 1 for r in rows])
        ax.plot(xp[~one], yp[~one], "o", mfc="white", mec=STEEL, mew=1.8, ms=7)
        ax.plot(xp[one], yp[one], "^", mfc=STEEL, mec=STEEL, ms=9, clip_on=False)
        ax.set_xlim(logit(1e-4), logit(1 - 1e-4))
        ax.set_ylim(logit(1e-4), top)
        ax.set_xticks(logit(ticks))
        ax.set_yticks(logit(ticks))
        ax.minorticks_off()
        ax.set_xticklabels(tl, fontsize=11)
        ax.set_yticklabels(tl if j == 0 else [], fontsize=11)
        ax.set_title(ttl, fontsize=14, loc="left")
        ax.text(
            0.96,
            0.05,
            f"ECE {ece:.4f}",
            transform=ax.transAxes,
            ha="right",
            fontsize=13,
            color=STEEL,
        )
        ax.set_xlabel("predicted probability")
        if j == 0:
            ax.set_ylabel("observed frequency")
    save(fig, "fig_E01_calibration")


# --------------------------------------------------------------- decision toy
def decision_toy():
    d = load("fig_decision_toy")["data"]
    y = np.asarray(d["y"])
    n = y.size
    x = np.arange(n)
    fig = canvas("Three summaries of one posterior, three different answers")
    gs = GridSpec(
        2,
        1,
        figure=fig,
        height_ratios=[1.7, 1],
        left=0.09,
        right=0.64,
        top=0.83,
        bottom=0.15,
        hspace=0.08,
    )
    ax = fig.add_subplot(gs[0])
    axb = fig.add_subplot(gs[1], sharex=ax)
    m, s = np.asarray(d["bayes_curve_mean"]), np.asarray(d["bayes_curve_sd"])
    ax.fill_between(x, m - 2 * s, m + 2 * s, color=STEEL, alpha=0.15, lw=0)
    ax.plot(x, m, color=STEEL, lw=1.8)
    ax.step(x, d["true_mean"], where="post", color=CRIMSON, lw=1.8)
    ax.step(x, d["map_curve"], where="post", color=FOREST, lw=2.0)
    ax.plot(x, y, "o", color="black", ms=5)
    ax.set_ylabel(r"$y$")
    plt.setp(ax.get_xticklabels(), visible=False)
    axb.vlines(np.arange(1, n) - 0.5, 0, d["boundary_marginals_conditional"], color=STEEL, lw=2.4)
    rows = [
        ("coordinatewise_modes", "most probable location\nof each boundary", STEEL, "v", 0.92),
        ("joint_map", "joint MAP partition", FOREST, "s", 0.78),
        ("posterior_mean_steps", "largest steps of the\nposterior mean", GOLD, "D", 0.64),
        ("true_cuts", "generating changes", CRIMSON, "|", 0.5),
    ]
    for key, _lab, c, mk, yy in rows:
        xs = np.asarray(d[key], float) - 0.5
        axb.plot(
            xs,
            np.full(xs.size, yy),
            mk,
            ms=10 if mk != "|" else 14,
            mfc="white" if mk != "|" else c,
            mec=c,
            mew=2.0,
            ls="none",
        )
    axb.set_ylim(0, 1.0)
    axb.set_ylabel(r"$P(\mathrm{boundary}\mid\hat k)$", fontsize=12.5)
    axb.set_xlabel("observation index")
    axb.set_xlim(-0.7, n - 0.3)
    lab_top = [
        ("data", "black"),
        ("truth", CRIMSON),
        ("joint MAP", FOREST),
        (r"posterior mean $\pm2$ sd", STEEL),
    ]
    for i, (t, c) in enumerate(lab_top):
        fig.text(0.665, 0.79 - i * 0.065, t, color=c, fontsize=13)
    for i, (_, lab, c, _mk, _) in enumerate(rows):
        fig.text(
            0.665,
            0.45 - i * 0.085,
            lab.replace("\n", " ") if "\n" not in lab else lab,
            color=c,
            fontsize=12,
            va="top",
            linespacing=1.0,
        )
    save(fig, "fig_decision_toy")


# --------------------------------------------------------------- misspecification
ROB = [
    (("gaussian_reference", "gaussian"), "Gaussian data, Gaussian fit", True),
    (("student_t3", "gaussian"), "Student $t_3$ data, Gaussian fit", False),
    (("overdispersed_poisson", "negbin"), "overdispersed counts, NB fit", True),
    (("overdispersed_poisson", "poisson"), "overdispersed counts, Poisson fit", False),
    (("beta_binomial", "binomial"), "beta-binomial counts, Binomial fit", False),
]


def e07():
    d = load("fig_E07_robustness")
    rob = ROB
    fig = canvas("A likelihood that is too narrow adds segments")
    gs = GridSpec(1, 2, figure=fig, left=0.38, right=0.97, top=0.82, bottom=0.17, wspace=0.1)
    ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    for i, (k, _lab, ok) in enumerate(rob):
        yy = len(rob) - 1 - i
        c = STEEL if ok else CRIMSON
        r = [r for r in d["rows"] if (r["data"], r["fit"]) == k and r["miss"] == "none"][0]
        errdots(ax1, yy, r["f1"], r["f1_lo"], r["f1_hi"], c, filled=ok)
        b = [r for r in d["k_bias"] if (r["data"], r["fit"]) == k and r["miss"] == "none"][0]
        ax2.barh(yy, b["mean_kmap_minus_ktrue"], color=c, height=0.55)
        ax2.text(
            b["mean_kmap_minus_ktrue"] + 0.12,
            yy,
            f"{b['mean_kmap_minus_ktrue']:+.2f}",
            va="center",
            fontsize=12,
            color=c,
        )
    for ax in (ax1, ax2):
        ax.set_ylim(-0.6, len(rob) - 0.4)
        ax.set_yticks(range(len(rob)))
    ax1.set_yticklabels([lab for _, lab, _ in reversed(rob)], fontsize=12.5)
    ax2.set_yticklabels([])
    ax1.set_xlim(0, 1.02)
    ax1.set_xticks([0, 0.5, 1])
    ax1.set_xlabel(r"F1 at $\tau=3$")
    ax2.axvline(0, color=GREY, lw=1, ls="--")
    ax2.set_xlim(-0.3, 7.4)
    ax2.set_xlabel(r"mean $\hat k - k^*$")
    fig.text(
        0.02,
        0.885,
        "complete data, 100 datasets per row; red: misspecified observation model",
        fontsize=11.5,
        color=GREY,
    )
    save(fig, "fig_E07_robustness")


# --------------------------------------------------------------- pooling
def e04():
    rows = load("fig_E04_pooled")["rows"]
    fs = sorted({r["f"] for r in rows})
    fig = canvas("Pooling sequences under one partition")
    gs = GridSpec(1, len(fs), figure=fig, left=0.09, right=0.98, top=0.7, bottom=0.17, wspace=0.08)
    ser = [
        ("pooled_own_f1", "pooled, vs each sequence's own changes", STEEL, "o"),
        ("pooled_union_f1", "pooled, vs union of all changes", GOLD, "s"),
        ("oracle_f1", "pooled within known groups", FOREST, "D"),
        ("indep_f1", "separate fits", BLACK, "^"),
    ]
    for j, f in enumerate(fs):
        ax = fig.add_subplot(gs[0, j])
        for k, (key, _lab, c, mk) in enumerate(ser):
            sub = sorted([r for r in rows if r["f"] == f], key=lambda r: r["S"])
            S = np.array([r["S"] for r in sub], float) * 2 ** ((k - 1.5) * 0.08)
            v = np.array([r[key] for r in sub])
            ax.plot(S, v, color=c, lw=1.8)
            vline_err(
                ax,
                S,
                v,
                [r[f"{key}_lo"] for r in sub],
                [r[f"{key}_hi"] for r in sub],
                c,
                marker=mk,
                ms=6.5,
            )
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 16, 64])
        ax.set_xticklabels(["1", "4", "16", "64"])
        ax.minorticks_off()
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("sequences pooled")
        share = {
            0: "all share the changes",
            0.25: "a quarter change elsewhere",
            0.5: "half change elsewhere",
        }.get(f, f"f = {f}")
        ax.set_title(share, fontsize=13, loc="left")
        if j == 0:
            ax.set_ylabel(r"F1 at $\tau=3$")
        else:
            ax.set_yticklabels([])
    h = [
        Line2D([], [], color=c, marker=mk, mfc="white", mec=c, mew=1.8, lw=1.8)
        for _, _, c, mk in ser
    ]
    fig.legend(
        h,
        [s[1] for s in ser],
        loc="upper center",
        bbox_to_anchor=(0.53, 0.885),
        ncol=2,
        columnspacing=1.2,
        fontsize=12,
    )
    save(fig, "fig_E04_pooled")


# --------------------------------------------------------------- array CGH
def cgh():
    d = load("fig_cgh")
    y = np.asarray(d["y0"])
    x = np.arange(y.size)
    fig = canvas("Array CGH: 43 subjects do not share one partition", h=4.8)
    gs = GridSpec(
        2,
        1,
        figure=fig,
        height_ratios=[1, 1.5],
        left=0.09,
        right=0.98,
        top=0.83,
        bottom=0.12,
        hspace=0.25,
    )
    ax = fig.add_subplot(gs[0])
    ax.scatter(x, y, s=1.5, color="0.55", lw=0, rasterized=True)
    ax.step(x, d["subject0"]["map_curve"], where="post", color=STEEL, lw=1.5)
    ax.set_ylim(np.percentile(y, 0.5) - 0.2, np.percentile(y, 99.5) + 0.2)
    ax.set_ylabel(r"$\log_2$ ratio", fontsize=12.5)
    ax.set_xlim(0, y.size)
    ax.set_title(
        f"subject 1, its own fit: $\\hat k = {len(d['subject0']['map_boundaries']) - 1}$",
        loc="left",
        color=STEEL,
        fontsize=13.5,
    )
    plt.setp(ax.get_xticklabels(), visible=False)
    axb = fig.add_subplot(gs[1], sharex=ax)
    for b in d["union"]["pooled_map_interior"]:
        axb.axvline(b, color=GOLD, lw=0.7, alpha=0.8, zorder=1)
    for s, r in enumerate(d["union"]["per_subject"]):
        bs = [b for b in r["map_boundaries"] if 0 < b < y.size]
        axb.vlines(bs, s + 0.15, s + 0.85, color=BLACK, lw=0.9, zorder=2)
    axb.set_ylim(len(d["union"]["per_subject"]), 0)
    axb.set_ylabel("subject")
    axb.set_xlabel("probe index")
    axb.set_yticks([0.5, 9.5, 19.5, 29.5, 39.5])
    axb.set_yticklabels(["1", "10", "20", "30", "40"])
    kp = len(d["union"]["pooled_map_interior"]) + 1
    fig.text(0.09, 0.885, "", fontsize=1)
    axb.set_title(
        f"black: boundaries of separate fits;  gold: one common partition ($\\hat k = {kp}$)",
        loc="left",
        fontsize=13,
    )
    save(fig, "fig_cgh")


# --------------------------------------------------------------- latent templates
def e05():
    rows = load("fig_E05_templates")["rows"]
    fig = canvas("Latent templates: recovered at moderate contrast, collapsed at weak")
    gs = GridSpec(1, 2, figure=fig, left=0.1, right=0.97, top=0.75, bottom=0.17, wspace=0.28)
    ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ser = [(2, "2 templates", STEEL, "o"), (3, "3 templates", FOREST, "s")]
    for k, (G, _lab, c, mk) in enumerate(ser):
        sub = sorted([r for r in rows if r["G"] == G and r["S"] == 48], key=lambda r: r["Delta"])
        D = np.array([r["Delta"] for r in sub]) + (k - 0.5) * 0.06
        for ax, key in ((ax1, "acc"), (ax2, "dup")):
            v = np.array([r[key] for r in sub])
            ax.plot(D, v, color=c, lw=1.8)
            vline_err(
                ax, D, v, [r[f"{key}_lo"] for r in sub], [r[f"{key}_hi"] for r in sub], c, marker=mk
            )
        ax1.axhline(1 / G, color=c, lw=1, ls=":")
    ax1.set_ylim(0.2, 1.04)
    ax1.set_ylabel("assignment accuracy")
    ax1.text(2.95, 0.36, "chance", color=GREY, fontsize=11.5, ha="right")
    ax2.set_ylim(-0.03, 1.03)
    ax2.set_ylabel("duplicate templates")
    for ax in (ax1, ax2):
        ax.set_xticks([0.5, 1.5, 3.0])
        ax.set_xlabel(r"contrast $\Delta$")
    h = [
        Line2D([], [], color=c, marker=mk, mfc="white", mec=c, mew=1.8, lw=1.8)
        for _, _, c, mk in ser
    ]
    fig.legend(h, [s[1] for s in ser], loc="upper right", bbox_to_anchor=(0.98, 0.9), ncol=2)
    fig.text(
        0.02,
        0.885,
        "48 sequences, 50 datasets per point, best of five restarts",
        fontsize=11.5,
        color=GREY,
    )
    save(fig, "fig_E05_templates")


# --------------------------------------------------------------- methylation
def methylation():
    d = load("fig_methylation")
    fr = np.asarray(d["fraction"])
    cov = np.asarray(d["coverage"])
    x = np.arange(fr.size)
    fig = canvas("CpG methylation: counts with and without overdispersion", h=4.8)
    gs = GridSpec(2, 1, figure=fig, left=0.08, right=0.98, top=0.83, bottom=0.14, hspace=0.25)
    for i, (key, c, lab) in enumerate(
        [("binomial", STEEL, "Binomial"), ("betabinomial", FOREST, "beta-binomial")]
    ):
        ax = fig.add_subplot(gs[i])
        ax.scatter(
            x, fr, s=np.clip(cov, 1, 60) * 0.12, color="0.55", lw=0, alpha=0.55, rasterized=True
        )
        ax.step(x, d[key]["map_curve"], where="post", color=c, lw=1.4 if key == "binomial" else 2.0)
        k = len(d[key]["map_boundaries"]) - 1
        ax.set_title(f"{lab}: $\\hat k = {k}$", loc="left", color=c, fontsize=14)
        ax.set_xlim(-5, fr.size + 5)
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("methylated\nfraction", fontsize=12.5)
        if i == 0:
            plt.setp(ax.get_xticklabels(), visible=False)
        else:
            ax.set_xlabel("CpG index (chromosome 21)")
    save(fig, "fig_methylation")


# --------------------------------------------------------------- held-out
def heldout():
    d = load("fig_heldout")
    sc = {}
    for r in d["scores"]:
        sc.setdefault((r["dataset"], r["model"]), {})[r["split"]] = r["log_score"]
    comps = [
        ("welllog", "WL-NIG", "WL-G", "well-log:\nvariance per segment\nminus one variance"),
        (
            "cgh",
            "CGH-NIG",
            "CGH-G1",
            "CGH subject 1:\nvariance per segment\nminus stated precisions",
        ),
        ("methylation", "METH-BB", "METH-BIN", "methylation:\nbeta-binomial\nminus Binomial"),
    ]
    fig = canvas("Held-out blocks: log score of the richer model minus the simpler one")
    gs = GridSpec(1, 1, figure=fig, left=0.33, right=0.97, top=0.82, bottom=0.17)
    ax = fig.add_subplot(gs[0])
    for i, (ds, a, b, _lab) in enumerate(comps):
        A, B = sc[(ds, a)], sc[(ds, b)]
        diff = np.array([A[s] - B[s] for s in sorted(A) if s in B])
        yy = len(comps) - 1 - i
        jit = np.linspace(-0.18, 0.18, diff.size)
        c = [FOREST if v > 0 else CRIMSON for v in diff]
        ax.scatter(diff, yy + jit, s=40, facecolor="white", edgecolor=c, lw=1.6, zorder=3)
        med = float(np.median(diff))
        ax.plot([med, med], [yy - 0.24, yy + 0.24], color=BLACK, lw=2.6, zorder=4)
        ax.text(
            0.99,
            yy + 0.36,
            f"richer model better in {int((diff > 0).sum())} of {diff.size} blocks",
            transform=ax.get_yaxis_transform(),
            ha="right",
            fontsize=11.5,
            color=GREY,
        )
    ax.axvline(0, color=GREY, lw=1, ls="--")
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlim(-40, 2000)
    ax.set_xticks([-10, 0, 10, 100, 1000])
    ax.set_xticklabels(["$-10$", "$0$", "$10$", "$100$", "$1000$"])
    ax.set_yticks(range(len(comps)))
    ax.set_yticklabels([c[3] for c in reversed(comps)], fontsize=12)
    ax.set_ylim(-0.6, len(comps) - 0.35)
    ax.set_xlabel("difference in held-out log score per block (nats); bar: median")
    save(fig, "fig_heldout")


# --------------------------------------------------------------- scaling
def e10():
    rows = load("fig_E10_scaling")["rows"]
    fig = canvas(r"Cost: $O(k_{\max} n^2)$ operations, $O(n^2)$ memory")
    gs = GridSpec(1, 2, figure=fig, left=0.1, right=0.97, top=0.8, bottom=0.17, wspace=0.3)
    ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    cols = {5: "#9DC3E6", 10: "#4A86C5", 20: "#1F3F66"}
    for k, c in cols.items():
        sub = sorted([r for r in rows if r["k_max"] == k], key=lambda r: r["n"])
        ax1.plot(
            [r["n"] for r in sub],
            [r["t"] for r in sub],
            color=c,
            marker="o",
            mfc="white",
            mec=c,
            mew=1.8,
            label=f"$k_{{\\max}}={k}$",
        )
    sub = sorted([r for r in rows if r["k_max"] == 20], key=lambda r: r["n"])
    mem = sorted({(r["n"], r["mem"]) for r in rows if r["k_max"] == 20})
    ax2.plot(
        [m[0] for m in mem],
        [m[1] / 1024 for m in mem],
        color=STEEL,
        marker="o",
        mfc="white",
        mec=STEEL,
        mew=1.8,
    )
    for ax in (ax1, ax2):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel(r"sequence length $n$")
        ax.set_xticks([128, 512, 2048, 4096])
        ax.set_xticklabels(["128", "512", "2048", "4096"])
        ax.minorticks_off()
    nn = np.array([128, 4096.0])
    t0 = [r for r in sub if r["n"] == 2048][0]["t"]
    ax1.plot(nn, t0 * (nn / 2048) ** 2, color=GREY, ls="--", lw=1)
    m0 = [m for m in mem if m[0] == 2048][0][1] / 1024
    ax2.plot(nn, m0 * (nn / 2048) ** 2, color=GREY, ls="--", lw=1)
    ax1.set_ylabel("time of a full fit (s)")
    ax2.set_ylabel("peak memory (GB)")
    ax1.legend(loc="upper left", fontsize=12)
    ax2.text(
        0.05,
        0.92,
        r"dashed: $\propto n^2$",
        transform=ax2.transAxes,
        va="top",
        fontsize=12,
        color=GREY,
    )
    fig.text(
        0.02,
        0.885,
        "one thread, two-core Linux machine, Gaussian model, median of repeated runs",
        fontsize=11.5,
        color=GREY,
    )
    save(fig, "fig_E10_scaling")


ALL = {
    "fig_gaussian_example": gaussian_example,
    "fig_E02_recovery": e02,
    "fig_E03_irregular": e03,
    "fig_E06_nonconjugate": e06,
    "fig_welllog": welllog,
    "fig_E01_calibration": e01,
    "fig_decision_toy": decision_toy,
    "fig_E07_robustness": e07,
    "fig_E04_pooled": e04,
    "fig_cgh": cgh,
    "fig_E05_templates": e05,
    "fig_methylation": methylation,
    "fig_heldout": heldout,
    "fig_E10_scaling": e10,
}


def main(argv=None):
    global DATA, OUT
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "names", nargs="*", metavar="name", help="figures to draw (default: all): " + ", ".join(ALL)
    )
    p.add_argument(
        "--data", type=Path, default=DATA, help="figure-data directory (default: the paper's)"
    )
    p.add_argument(
        "--out", type=Path, default=OUT, help="output directory (default: build/social/figures)"
    )
    a = p.parse_args(argv)
    unknown = sorted(set(a.names) - set(ALL))
    if unknown:
        p.error("unknown figure(s): " + ", ".join(unknown))
    DATA, OUT = a.data, a.out
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in ALL.items():
        if not a.names or name in a.names:
            fn()


if __name__ == "__main__":
    main()
