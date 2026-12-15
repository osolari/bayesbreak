"""Stage B: render manuscript figures from ``shared/figures/data/*.json``.

Imports only matplotlib, numpy and the house style; reads only the extracted
figure data written by ``extract.py`` and writes PDF (manuscript) and PNG
(website) files plus a provenance sidecar ``<name>.json`` into
``shared/figures/results``. Then mirrors the generated trees into the book
package and the website figure folder.

Usage::

    python scripts/figures/render.py --all
    python scripts/figures/render.py --only fig_E10_scaling --outdir /tmp/figs
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import _paths  # noqa: E402
import _style as S  # noqa: E402
from _style import plt  # noqa: E402

_DATA_DIR = _paths.FIG_DATA
_TAB_DATA_DIR = _paths.TAB_DATA


def _require_csv(name: str) -> Path:
    p = _DATA_DIR / name
    if not p.exists():
        raise FileNotFoundError(f"Required figure data not found: {p}\nRun: python scripts/figures/extract.py --only <figure>")
    return p


def _require_table_csv(name: str) -> Path:
    p = _TAB_DATA_DIR / name
    if not p.exists():
        raise FileNotFoundError(f"Required table data not found: {p}")
    return p


def _load(name: str) -> dict:
    return json.loads(_require_csv(f"{name}.json").read_text())


def _finish(fig, out: Path, name: str, data: dict) -> None:
    paths = S.save(fig, out, name)
    side = {
        "figure": name,
        "data_file": str((_DATA_DIR / f"{name}.json").relative_to(_paths.ROOT)),
        "data_sha256": hashlib.sha256((_DATA_DIR / f"{name}.json").read_bytes()).hexdigest(),
        "provenance": data.get("provenance"),
        "renderer": "scripts/figures/render.py",
        "outputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.suffix == ".pdf"},
    }
    (out / f"{name}.json").write_text(json.dumps(side, indent=2) + "\n")


def _err(ax, x, y, lo, hi, c, *, marker="o", filled=False, ms=S.MARK_S, label=None, dx=0.0):
    x = np.asarray(x, float) + dx
    ax.errorbar(x, y, yerr=[np.asarray(y) - np.asarray(lo), np.asarray(hi) - np.asarray(y)], fmt="none",
                ecolor=c, elinewidth=0.7, capsize=0, zorder=2)
    ax.plot(x, y, marker, ms=ms, mfc=c if filled else "white", mec=c, mew=0.9, ls="none", zorder=3, label=label)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def render_fig_gaussian_example(out: Path) -> None:
    D = _load("fig_gaussian_example")
    d = D["data"]
    y = np.asarray(d["y"])
    n = y.size
    t = np.arange(n)
    fig = plt.figure(figsize=(S.FULL_W, 4.1))
    gs = fig.add_gridspec(3, 2, width_ratios=[5.2, 1], height_ratios=[2.2, 1, 1], hspace=0.28, wspace=0.08)
    ax = fig.add_subplot(gs[0, 0])
    m, sd = np.asarray(d["bayes_curve_mean"]), np.asarray(d["bayes_curve_sd"])
    S.band(ax, t, m - 2 * sd, m + 2 * sd, S.CAT["steelblue"], alpha=0.2)
    ax.plot(t, y, "o", ms=1.8, color="black", alpha=0.45, mew=0)
    ax.step(t, d["map_curve"], where="mid", color=S.CAT["steelblue"], lw=1.4)
    ax.plot(t, m, color=S.CAT["steelblue"], lw=0.8, ls=(0, (3, 1.5)))
    ax.step(t, d["true_mean"], where="mid", color=S.TRUTH, lw=0.9)
    ax.set_ylabel(r"$y_r$")
    ax.set_ylim(-1.2, 2.25)
    ax.text(0.01, 0.97, "truth", color=S.TRUTH, transform=ax.transAxes, va="top", fontsize=7)
    ax.text(0.10, 0.97, r"MAP fit ($\hat k=%d$)" % d["k_map"], color=S.CAT["steelblue"], transform=ax.transAxes, va="top", fontsize=7)
    ax.text(0.31, 0.97, r"Bayes mean (dashed) $\pm 2$ sd, mixed over $k$", color=S.label_colour(S.CAT["steelblue"]), transform=ax.transAxes, va="top", fontsize=7)
    axk = fig.add_subplot(gs[0, 1])
    pk = np.asarray(d["k_posterior"])
    axk.bar(np.arange(1, pk.size + 1), pk, color=S.CAT["steelblue"], width=0.7)
    axk.set_xticks([1, 3, 5, 7, 9])
    axk.set_ylim(0, 1)
    axk.set_xlabel(r"$k$")
    axk.yaxis.set_label_position("right")
    axk.tick_params(labelleft=False, labelright=True)
    axk.set_ylabel(r"$p(k\mid y)$")
    axb = fig.add_subplot(gs[1, 0], sharex=ax)
    cuts = np.arange(1, n)
    axb.vlines(cuts, 0, d["boundary_marginals_mixed"], color=S.CAT["steelblue"], lw=0.8)
    for c in d["true_cuts"]:
        axb.plot([c], [1.1], marker="v", ms=3.5, color=S.TRUTH, clip_on=False)
    for c in d["map_boundaries"][1:-1]:
        axb.plot([c], [1.1], marker="v", ms=3.5, mfc="white", mec=S.CAT["steelblue"], mew=0.8, clip_on=False)
    axb.set_ylim(0, 1)
    axb.set_ylabel(r"$P(b_h{=}1\mid y)$")
    axc = fig.add_subplot(gs[2, 0], sharex=ax)
    axc.plot(cuts, d["window_events_tau2"], color="black", lw=0.9)
    axc.set_ylim(0, 1)
    axc.set_ylabel("window, $\\tau=2$")
    axc.set_xlabel("observation index")
    ax.set_xlim(-1, n)
    for a in (ax, axb):
        a.tick_params(labelbottom=False)
    for a, lab in zip((ax, axk, axb, axc), "abcd"):
        S.panel_label(a, lab, dx=-0.075 if a is not axk else -0.3)
    _finish(fig, out, "fig_gaussian_example", D)


def render_fig_E01_recovery(out: Path) -> None:
    D = _load("fig_E01_recovery")
    rows = D["rows"]
    ns = sorted({r["n"] for r in rows})
    col = dict(zip(ns, S.ramp(len(ns) + 1)[1:]))
    metrics = [("f1", r"F1 at $\tau=3$"), ("exact", r"$P(\hat k = k^\ast)$"), ("mae", r"$|\hat k - k^\ast|$")]
    fig, axes = plt.subplots(len(metrics), 2, figsize=(S.FULL_W, 4.6), sharex=True, gridspec_kw=dict(hspace=0.12, wspace=0.08))
    for j, k in enumerate((3, 6)):
        for i, (key, lab) in enumerate(metrics):
            ax = axes[i, j]
            for n in ns:
                sub = sorted((r for r in rows if r["n"] == n and r["k_true"] == k and r["prior"] == "geometric_0.25"),
                             key=lambda r: r["delta"])
                x = np.array([r["delta"] for r in sub])
                dx = -0.03 if n == ns[0] else 0.03
                ax.plot(x + dx, [r[key] for r in sub], color=col[n], lw=S.LINE_W)
                _err(ax, x, [r[key] for r in sub], [r[key + "_lo"] for r in sub], [r[key + "_hi"] for r in sub],
                     col[n], marker="o", filled=False, dx=dx)
                # count-prior ablation (two jump sizes): markers only, no interpolation
                for prior, c, mk, off in (("geometric_0.5", S.CAT["forestgreen"], "s", 0.09), ("uniform", S.CAT["goldenrod"], "D", 0.15)):
                    sa = sorted((r for r in rows if r["n"] == n and r["k_true"] == k and r["prior"] == prior), key=lambda r: r["delta"])
                    if not sa:
                        continue
                    xa = np.array([r["delta"] for r in sa])
                    _err(ax, xa, [r[key] for r in sa], [r[key + "_lo"] for r in sa], [r[key + "_hi"] for r in sa],
                         c, marker=mk, filled=(n == ns[-1]), dx=dx + off)
            if key in ("f1", "exact"):
                ax.set_ylim(-0.03, 1.03)
            if j == 0:
                ax.set_ylabel(lab)
            else:
                ax.tick_params(labelleft=False)
            if i == 0:
                ax.set_title(rf"$k^\ast = {k}$", loc="left")
        axes[-1, j].set_xlabel(r"jump size $\Delta/\sigma$")
    for i in range(len(metrics)):
        lo = min(axes[i, 0].get_ylim()[0], axes[i, 1].get_ylim()[0])
        hi = max(axes[i, 0].get_ylim()[1], axes[i, 1].get_ylim()[1])
        axes[i, 0].set_ylim(lo, hi)
        axes[i, 1].set_ylim(lo, hi)
    ax = axes[0, 1]
    xs = max(r["delta"] for r in rows)
    handles = [plt.Line2D([], [], color=col[n], lw=S.LINE_W, marker="o", mfc="white", ms=S.MARK_S,
                          label=rf"$p(k)\propto 4^{{-(k-1)}}$, $n={n}$") for n in ns]
    handles += [plt.Line2D([], [], color=S.CAT["forestgreen"], ls="none", marker="s", ms=S.MARK_S, label=r"$p(k)\propto 2^{-(k-1)}$"),
                plt.Line2D([], [], color=S.CAT["goldenrod"], ls="none", marker="D", ms=S.MARK_S, label=r"uniform $p(k)$")]
    axes[-1, 0].legend(handles=handles, loc="upper right", fontsize=6.5, ncol=1)
    for a, lab in zip(axes.flat, "abcdef"):
        S.panel_label(a, lab, dx=-0.12 if a in axes[:, 0] else -0.05)
    _finish(fig, out, "fig_E01_recovery", D)


def render_fig_E01_calibration(out: Path) -> None:
    D = _load("fig_E01_calibration")
    fig, axes = plt.subplots(1, 2, figsize=(S.FULL_W, 2.7), gridspec_kw=dict(wspace=0.32))
    for ax, key, title in ((axes[0], "marginal", r"boundary event $b_h$"),
                           (axes[1], "window", r"window event, $\tau=2$")):
        bins = [b for b in D[key] if b["count"] >= 20]  # bins with fewer than 20 cuts are not drawn
        x = np.array([b["mean_pred"] for b in bins])
        y = np.array([b["freq"] for b in bins])
        lo = np.array([b["lo"] for b in bins])
        hi = np.array([b["hi"] for b in bins])
        lim = (8e-5, 1 - 8e-5)
        g = np.array([lim[0], lim[1]])
        S.guide(ax, g, g)
        ax.text(0.04, 0.96, "dashed: perfect calibration", transform=ax.transAxes, ha="left", va="top",
                fontsize=6.5, color=S.GUIDE_TEXT)
        yc = np.clip(y, lim[0], lim[1])
        loc, hic = np.clip(lo, lim[0], lim[1]), np.clip(hi, lim[0], lim[1])
        ax.errorbar(x, yc, yerr=[yc - loc, hic - yc], fmt="none", ecolor=S.CAT["steelblue"], elinewidth=0.7)
        S.summary_line(ax, x, yc, S.CAT["steelblue"])
        top = y >= lim[1]
        if top.any():
            ax.plot(x[top], yc[top], "^", ms=4, color=S.CAT["steelblue"], clip_on=False)
        ax.set_xscale("logit")
        ax.set_yscale("logit")
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_xlabel("predicted probability")
        ax.set_ylabel("observed frequency")
        ax.set_title(title, loc="left")
        cnt = np.array([b["count"] for b in bins])
        for ii, (xi, ci) in enumerate(zip(x, cnt)):
            ax.annotate(f"{ci:,}".replace(",", r"\,") if ci < 1000 else f"{ci/1000:.0f}k", (xi, lim[0]), xytext=(0, 2 + 7 * (ii % 2)),
                        textcoords="offset points", ha="center", va="bottom", fontsize=5.5, color=S.GUIDE_TEXT)
    for a, lab in zip(axes, "ab"):
        S.panel_label(a, lab, dx=-0.2)
    _finish(fig, out, "fig_E01_calibration", D)


FAMILY_LABEL = {"gaussian": "Gaussian", "poisson": "Poisson", "binomial": "Binomial",
                "negbin": "Neg. binomial", "beta_obs": "Beta response"}


def render_fig_E02_recovery(out: Path) -> None:
    D = _load("fig_E02_recovery")
    rows = D["rows"]
    fams = list(dict.fromkeys(r["family"] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(S.FULL_W, 2.4), sharey=True, gridspec_kw=dict(wspace=0.06))
    for ax, key, lab in ((axes[0], "f1", r"F1 at $\tau=3$"), (axes[1], "exact", r"$P(\hat k=k^\ast)$")):
        for i, f in enumerate(fams):
            sub = sorted((r for r in rows if r["family"] == f), key=lambda r: r["value"])
            for r, filled, dy in ((sub[0], False, 0.12), (sub[1], True, -0.12)):
                _err(ax, [r[key]], [i + dy], [i + dy], [i + dy], S.CAT["steelblue"], filled=filled)
                ax.hlines(i + dy, r[key + "_lo"], r[key + "_hi"], color=S.CAT["steelblue"], lw=0.7)
        ax.set_xlim(-0.03, 1.03)
        ax.set_xlabel(lab)
    axes[0].set_yticks(range(len(fams)))
    axes[0].set_yticklabels([FAMILY_LABEL.get(f, f) for f in fams])
    axes[0].invert_yaxis()
    h = [plt.Line2D([], [], marker="o", mfc="white", mec=S.CAT["steelblue"], ls="none", label="weaker effect"),
         plt.Line2D([], [], marker="o", mfc=S.CAT["steelblue"], mec=S.CAT["steelblue"], ls="none", label="stronger effect")]
    axes[1].legend(handles=h, loc="center left", fontsize=6.5)
    for a, lab in zip(axes, "ab"):
        S.panel_label(a, lab, dx=-0.08 if lab == "b" else -0.3)
    _finish(fig, out, "fig_E02_recovery", D)


PRIOR_LABEL = {"uniform": "A uniform", "gap_hazard": "B gap hazard", "length_cohesion": "C span cohesion",
               "combined": "D combined", "poisson_gap": "E Poisson gap"}
PRIOR_COL = {"uniform": "black", "gap_hazard": S.CAT["steelblue"], "length_cohesion": S.CAT["forestgreen"],
             "combined": S.CAT["goldenrod"], "poisson_gap": S.CAT["crimson"]}


def render_fig_E03_irregular(out: Path) -> None:
    D = _load("fig_E03_irregular")
    pr = D["paired"]
    alts = [p for p in PRIOR_LABEL if p != "uniform"]
    gaps = [1, 4, 16]
    fig, axes = plt.subplots(1, 3, figsize=(S.FULL_W, 2.45), gridspec_kw=dict(wspace=0.45))
    panels = (("[60, 120]", "window_gap_pm3", "change at the gap", r"$\Delta P(\mathrm{boundary\ within}\ \pm3\ \mathrm{of\ gap})$"),
              ("[60, 180]", "window_gap_pm3", "no change at the gap", r"$\Delta P(\mathrm{boundary\ within}\ \pm3\ \mathrm{of\ gap})$"),
              ("[60, 120]", "f1", "change at the gap", r"$\Delta$F1 at $\tau=3$"))
    for ax, (tmpl, metric, title, ylab) in zip(axes, panels):
        S.hline_guide(ax, 0.0)
        for j, p in enumerate(alts):
            sub = sorted((r for r in pr if r["prior"] == p and r["true_template"] == tmpl and r["metric"] == metric),
                         key=lambda r: float(r["gap"]))
            x = np.arange(len(sub)) + 0.16 * (j - 1.5)
            v = [float(r["mean_difference_vs_uniform"]) for r in sub]
            ax.plot(x, v, color=PRIOR_COL[p], lw=0.8, zorder=2)
            _err(ax, x, v, [float(r["ci_lo"]) for r in sub], [float(r["ci_hi"]) for r in sub], PRIOR_COL[p])
        ax.set_xticks(range(len(gaps)))
        ax.set_xticklabels([str(g) for g in gaps])
        ax.set_xlim(-0.5, len(gaps) - 0.5)
        ax.set_xlabel(r"gap width $G$")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="center", fontsize=7)
    h = [plt.Line2D([], [], color=PRIOR_COL[p], marker="o", mfc="white", ms=S.MARK_S, label=PRIOR_LABEL[p] + " minus A") for p in alts]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1), fontsize=6.5)
    for a, lab in zip(axes, "abc"):
        S.panel_label(a, lab, dx=-0.34)
    _finish(fig, out, "fig_E03_irregular", D)


def render_fig_E04_pooled(out: Path) -> None:
    D = _load("fig_E04_pooled")
    rows = D["rows"]
    fs = sorted({r["f"] for r in rows})
    series = [("pooled_own_f1", "pooled vs own truth", S.CAT["steelblue"], "o"),
              ("pooled_union_f1", "pooled vs union", S.CAT["goldenrod"], "D"),
              ("oracle_f1", "known-group oracle", S.CAT["forestgreen"], "s"),
              ("indep_f1", "independent", "black", "^")]
    fig, axes = plt.subplots(1, len(fs), figsize=(S.FULL_W, 2.4), sharey=True, gridspec_kw=dict(wspace=0.06))
    dodge = dict(zip([s[0] for s in series], (0.90, 0.965, 1.035, 1.11)))  # coincident series stay visible
    for ax, f in zip(axes, fs):
        for key, lab, c, mk in series:
            sub = sorted((r for r in rows if r["f"] == f), key=lambda r: r["S"])
            Sv = [r["S"] * dodge[key] for r in sub]
            ax.plot(Sv, [r[key] for r in sub], color=c, lw=S.LINE_W)
            _err(ax, Sv, [r[key] for r in sub], [r[key + "_lo"] for r in sub], [r[key + "_hi"] for r in sub], c, marker=mk)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 16, 64])
        ax.set_xticklabels(["1", "4", "16", "64"])
        ax.minorticks_off()
        ax.set_xlim(0.75, 85)
        ax.set_xlabel(r"sequences $S$")
        ax.set_title(rf"$f={f:g}$", loc="center")
        ax.set_ylim(0.6, 1.02)
    axes[0].set_ylabel(r"F1 at $\tau=3$")
    h = [plt.Line2D([], [], color=c, marker=mk, mfc="white", ms=S.MARK_S, label=lab) for _, lab, c, mk in series]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1), fontsize=6.5)
    for a, lab in zip(axes, "abc"):
        S.panel_label(a, lab, dx=-0.12 if lab == "a" else -0.04)
    _finish(fig, out, "fig_E04_pooled", D)


def render_fig_E05_templates(out: Path) -> None:
    D = _load("fig_E05_templates")
    rows = [r for r in D["rows"] if r["G"] > 1]
    Ss = sorted({r["S"] for r in rows})
    col = dict(zip(Ss, [S.ramp(3)[1], S.ramp(3)[2]]))
    fig, axes = plt.subplots(2, 2, figsize=(S.FULL_W, 3.6), sharex=True, gridspec_kw=dict(hspace=0.12, wspace=0.08))
    for j, G in enumerate((2, 3)):
        for i, (key, lab) in enumerate((("acc", "assignment accuracy"), ("dup", "duplicate-template rate"))):
            ax = axes[i, j]
            for k, s in enumerate(Ss):
                sub = sorted((r for r in rows if r["G"] == G and r["S"] == s), key=lambda r: r["Delta"])
                x = [r["Delta"] for r in sub]
                dx = -0.04 if k == 0 else 0.04
                ax.plot(np.asarray(x) + dx, [r[key] for r in sub], color=col[s], lw=S.LINE_W)
                _err(ax, x, [r[key] for r in sub], [r[key + "_lo"] for r in sub], [r[key + "_hi"] for r in sub], col[s], dx=dx)
            ax.set_ylim(-0.03, 1.03)
            if j == 0:
                ax.set_ylabel(lab)
            else:
                ax.tick_params(labelleft=False)
            if i == 0:
                ax.set_title(rf"$G={G}$ templates", loc="left")
                if key == "acc":
                    S.hline_guide(ax, 1.0 / G)
            axes[-1, j].set_xlabel(r"template separation $\Delta$")
    h = [plt.Line2D([], [], color=col[s], marker="o", mfc="white", ms=S.MARK_S, label=rf"$S={s}$") for s in Ss]
    axes[0, 1].legend(handles=h, loc="lower right", fontsize=6.5)
    for a, lab in zip(axes.flat, "abcd"):
        S.panel_label(a, lab, dx=-0.12 if a in axes[:, 0] else -0.05)
    _finish(fig, out, "fig_E05_templates", D)


def render_fig_E06_nonconjugate(out: Path) -> None:
    D = _load("fig_E06_nonconjugate")
    rows = D["blocks"]
    ps = sorted({r["p"] for r in rows})
    meths = [("la", "Laplace", S.CAT["steelblue"], "o"), ("jj", "Jaakkola-Jordan", S.CAT["goldenrod"], "s"),
             ("ep", "EP", S.CAT["forestgreen"], "D")]
    fig = plt.figure(figsize=(S.FULL_W, 4.5))
    gs_top = fig.add_gridspec(1, 3, left=0.09, right=0.98, top=0.88, bottom=0.6, wspace=0.08)
    gs_bot = fig.add_gridspec(1, 2, left=0.09, right=0.98, top=0.45, bottom=0.08, wspace=0.45, width_ratios=[2.2, 1])
    top = [fig.add_subplot(gs_top[0, i]) for i in range(3)]
    for ax, p in zip(top, ps):
        for m, lab, c, mk in meths:
            sub = sorted((r for r in rows if r["p"] == p), key=lambda r: r["B"])
            B = np.array([r["B"] for r in sub], float)
            # all approximations fall below the reference: plot reference minus approximation
            med = -np.array([r[m + "_median"] for r in sub])
            ax.fill_between(B, [-r[m + "_q90"] for r in sub], [-r[m + "_q10"] for r in sub], color=c, alpha=0.15, lw=0)
            S.summary_line(ax, B, med, c, marker=mk)
        ax.set_xscale("log", base=2)
        ax.set_xticks([4, 16, 64])
        ax.set_xticklabels(["4", "16", "64"])
        ax.set_yscale("log")
        ax.set_xlabel(r"block length $B$")
        ax.text(0.96, 0.05, rf"$p={p:g}$", transform=ax.transAxes, va="bottom", ha="right", fontsize=7)
        if ax is not top[0]:
            ax.tick_params(labelleft=False)
    lo = min(a.get_ylim()[0] for a in top)
    hi = max(a.get_ylim()[1] for a in top)
    for a in top:
        a.set_ylim(lo, hi)
    top[0].set_ylabel(r"$\ell_{ij} - \hat\ell_{ij}$ (nats)")
    h = [plt.Line2D([], [], color=c, marker=mk, mfc="white", ms=S.MARK_S, label=lab) for _, lab, c, mk in meths]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.53, 0.99), fontsize=7)
    bot1 = fig.add_subplot(gs_bot[0, 0])
    bot2 = fig.add_subplot(gs_bot[0, 1])
    fid = D["fidelity"]
    names = {"laplace": ("Laplace", S.CAT["steelblue"]), "jj": ("Jaakkola-Jordan", S.CAT["goldenrod"]), "ep": ("EP", S.CAT["forestgreen"])}
    for m, (lab, c) in names.items():
        bot1.plot(np.asarray(fid[m]["certificate"]), np.asarray(fid[m]["logodds_err"]), "o", ms=2.6, mfc="white", mec=c, mew=0.7)
    rates = ", ".join(f"{names[m][0]} {100 * fid[m]['certificate_holds_rate']:.0f}%" for m in names)
    bot1.text(0.98, 0.04, "pairwise bound held: " + rates, transform=bot1.transAxes, ha="right", va="bottom",
              fontsize=6.5, color=S.GUIDE_TEXT)
    bot1.set_xscale("log")
    bot1.set_yscale("log")
    bot1.set_xlabel(r"certificate $E_{\hat k}$ (nats)")
    bot1.set_ylabel("largest count log-odds error")
    tv = [np.asarray(fid[m]["tv"]) for m in names]
    bp = bot2.boxplot(tv, vert=True, widths=0.55, patch_artist=True, showfliers=False,
                      medianprops=dict(color="black", lw=0.9), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    for patch, (lab, c) in zip(bp["boxes"], names.values()):
        patch.set_facecolor("white")
        patch.set_edgecolor(c)
        patch.set_linewidth(0.9)
    bot2.set_xticks([1, 2, 3])
    bot2.set_xticklabels(["Laplace", "JJ", "EP"])
    bot2.set_yscale("log")
    bot2.set_ylabel(r"TV distance of $p(k\mid y)$")
    for a, lab in zip(top + [bot1, bot2], "abcde"):
        S.panel_label(a, lab, dx=-0.2 if a in (top[0],) else (-0.1 if a is bot1 else (-0.32 if a is bot2 else -0.06)))
    _finish(fig, out, "fig_E06_nonconjugate", D)


MISS = ["none", "mcar_10", "mcar_30", "single_block_15"]
MISS_LABEL = {"none": "complete", "mcar_10": "MCAR 10%", "mcar_30": "MCAR 30%", "single_block_15": "block 15%"}
COND = [("gaussian_reference", "gaussian", "Gaussian, correct"), ("student_t3", "gaussian", r"Student $t_3$, Gaussian fit"),
        ("overdispersed_poisson", "negbin", "overdispersed, NB fit"), ("overdispersed_poisson", "poisson", "overdispersed, Poisson fit"),
        ("beta_binomial", "binomial", "beta-binomial, binomial fit")]


def render_fig_E07_robustness(out: Path) -> None:
    D = _load("fig_E07_robustness")
    rows = D["rows"]
    cols = S.ramp(len(MISS))
    fig, axes = plt.subplots(1, 3, figsize=(S.FULL_W, 2.6), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, key, lab in ((axes[0], "f1", r"F1 at $\tau=3$"), (axes[1], "exact", r"$P(\hat k=k^\ast)$")):
        for i, (dfam, ffam, _) in enumerate(COND):
            for j, m in enumerate(MISS):
                r = next((r for r in rows if r["data"] == dfam and r["fit"] == ffam and r["miss"] == m), None)
                if r is None:
                    continue
                yy = i + (j - 1.5) * 0.16
                ax.hlines(yy, r[key + "_lo"], r[key + "_hi"], color=cols[j], lw=0.7)
                ax.plot(r[key], yy, "o", ms=S.MARK_S, mfc="white", mec=cols[j], mew=0.9)
        ax.set_xlim(-0.03, 1.03)
        ax.set_xlabel(lab)
    kb = D["k_bias"]
    for i, (dfam, ffam, _) in enumerate(COND):
        for j, m in enumerate(MISS):
            r = next((r for r in kb if r["data"] == dfam and r["fit"] == ffam and r["miss"] == m), None)
            if r is None:
                continue
            axes[2].plot(r["mean_kmap_minus_ktrue"], i + (j - 1.5) * 0.16, "o", ms=S.MARK_S, mfc="white", mec=cols[j], mew=0.9)
    S.vline_guide(axes[2], 0.0)
    axes[2].set_xlabel(r"mean $\hat k - k^\ast$")
    axes[0].set_yticks(range(len(COND)))
    axes[0].set_yticklabels([c[2] for c in COND])
    axes[0].invert_yaxis()
    h = [plt.Line2D([], [], color=cols[j], marker="o", mfc="white", ls="none", ms=S.MARK_S, label=MISS_LABEL[m]) for j, m in enumerate(MISS)]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.6, -0.1), fontsize=6.5)
    for a, lab in zip(axes, "abc"):
        S.panel_label(a, lab, dx=-0.08 if lab != "a" else -0.05)
    _finish(fig, out, "fig_E07_robustness", D)


def render_fig_E08_prediction(out: Path) -> None:
    D = _load("fig_E08_prediction")
    rows = D["rows"]
    order = ["gaussian", "poisson", "binomial", "beta_obs"]
    fams = sorted(dict.fromkeys(r["family"] for r in rows), key=lambda f: order.index(f) if f in order else 99)
    fig, axes = plt.subplots(1, 2, figsize=(S.FULL_W, 2.2), sharey=True, gridspec_kw=dict(wspace=0.06))
    for i, f in enumerate(fams):
        sub = sorted((r for r in rows if r["family"] == f), key=lambda r: r["value"])
        for r, filled, dy in ((sub[0], False, 0.12), (sub[1], True, -0.12)):
            axes[0].hlines(i + dy, r["gain_lo"], r["gain_hi"], color=S.CAT["steelblue"], lw=0.7)
            axes[0].plot(r["gain"], i + dy, "o", ms=S.MARK_S, mfc=S.CAT["steelblue"] if filled else "white", mec=S.CAT["steelblue"], mew=0.9)
            for key, col, mk in (("cov_nochange", S.CAT["steelblue"], "o"), ("cov_change", S.CAT["crimson"], "s")):
                m, lo, hi = r[key]
                if np.isfinite(m):
                    axes[1].hlines(i + dy, lo, hi, color=col, lw=0.7)
                    axes[1].plot(m, i + dy, mk, ms=S.MARK_S, mfc=col if filled else "white", mec=col, mew=0.9)
    S.vline_guide(axes[0], 0.0)
    S.vline_guide(axes[1], 0.95)
    axes[0].set_xscale("symlog", linthresh=0.1)
    axes[0].set_xlim(-0.12, 8.0)
    he = [plt.Line2D([], [], color=S.CAT["steelblue"], marker="o", mfc="white", ls="none", ms=S.MARK_S, label="weaker effect"),
          plt.Line2D([], [], color=S.CAT["steelblue"], marker="o", ls="none", ms=S.MARK_S, label="stronger effect")]
    axes[0].legend(handles=he, loc="upper right", fontsize=6.5)
    axes[0].set_xlabel("mean log predictive gain over one segment (nats)")
    axes[1].set_xlabel("coverage of 95% predictive intervals")
    axes[1].set_xlim(0.0, 1.02)
    h = [plt.Line2D([], [], color=S.CAT["steelblue"], marker="o", ls="none", ms=S.MARK_S, label="window without change"),
         plt.Line2D([], [], color=S.CAT["crimson"], marker="s", ls="none", ms=S.MARK_S, label="window with change")]
    axes[1].legend(handles=h, loc="center left", fontsize=6.5)
    axes[0].set_yticks(range(len(fams)))
    axes[0].set_yticklabels([FAMILY_LABEL.get(f, f) for f in fams])
    axes[0].invert_yaxis()
    for a, lab in zip(axes, "ab"):
        S.panel_label(a, lab, dx=-0.3 if lab == "a" else -0.05)
    _finish(fig, out, "fig_E08_prediction", D)


def render_fig_E10_scaling(out: Path) -> None:
    D = _load("fig_E10_scaling")
    rows = D["rows"]
    base = [r for r in rows if not r["extended"]]
    ks = sorted({r["k_max"] for r in base})
    cols = S.ramp(len(ks))
    fig, axes = plt.subplots(1, 3, figsize=(S.FULL_W, 2.45), gridspec_kw=dict(wspace=0.55))

    def logx(ax, lo, hi, ticks):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(int(v)) for v in ticks])
        ax.minorticks_off()
        ax.set_xlabel(r"sequence length $n$")

    nall = sorted({r["n"] for r in rows})
    # (a) end-to-end time, vectorised recursions, every k_max
    ax = axes[0]
    logx(ax, nall[0] / 1.2, nall[-1] * 4.0, [128, 1024, 4096])
    ends = []
    for k, c in zip(ks, cols):
        sub = sorted((r for r in rows if r["k_max"] == k), key=lambda r: r["n"])
        S.summary_line(ax, [r["n"] for r in sub], [r["t"] for r in sub], c)
        ends.append((sub[-1]["n"], sub[-1]["t"], rf"$k_{{\max}}={k}$", c))
    ref = np.array(nall, float)
    t0 = min(r["t"] for r in rows if r["n"] == nall[0] and r["k_max"] == ks[-1])
    S.guide(ax, ref, t0 * (ref / ref[0]) ** 2, text=r"$\propto n^2$", at=2)
    ax.set_ylabel("wall time per fit (s)")
    ax.set_title("complete fit", loc="left", fontsize=7)
    fig.canvas.draw()
    S.direct_labels(ax, [e[0] for e in ends], [e[1] for e in ends], [e[2] for e in ends], [e[3] for e in ends], dx=5)
    # (b) forward and backward recursions, loop and vectorised, k_max = 20
    ax = axes[1]
    kv = ks[-1]
    sub = sorted((r for r in rows if r["k_max"] == kv), key=lambda r: r["n"])
    logx(ax, sub[0]["n"] / 1.2, sub[-1]["n"] * 4.0, [128, 1024, 4096])
    loop = [(r["n"], r["fb_loop"]) for r in sub if r["fb_loop"] is not None]
    S.summary_line(ax, [a for a, _ in loop], [b for _, b in loop], S.CAT["black"])
    S.summary_line(ax, [r["n"] for r in sub], [r["fb_vec"] for r in sub], S.CAT["steelblue"])
    nv = np.array([r["n"] for r in sub], float)
    S.guide(ax, nv, sub[0]["fb_vec"] * (nv / nv[0]) ** 2, text=r"$\propto n^2$", at=4, offset=(4, -9), ha="left")
    ax.set_ylabel("recursion time (s)")
    ax.set_ylim(top=40)
    ax.set_title(rf"recursions, $k_{{\max}}={kv}$", loc="left", fontsize=7)
    ax.annotate("loop", (loop[1][0], loop[1][1]), xytext=(-2, 7), textcoords="offset points",
                ha="right", va="bottom", color=S.CAT["black"], fontsize=7)
    ax.annotate("vectorised", (sub[2]["n"], sub[2]["fb_vec"]), xytext=(6, -2), textcoords="offset points",
                ha="left", va="top", color=S.CAT["steelblue"], fontsize=7)
    # (c) peak memory
    ax = axes[2]
    mem = sorted({(r["n"], r["mem"]) for r in rows if r["k_max"] == ks[0] or r["extended"]})
    nm = np.array([a for a, _ in mem], float)
    mv = np.array([b for _, b in mem], float)
    logx(ax, nm[0] / 1.2, nm[-1] * 1.5, [128, 1024, 4096])
    S.summary_line(ax, nm, mv, "black")
    S.guide(ax, nm, mv[0] * (nm / nm[0]) ** 2, text=r"$\propto n^2$", at=3, offset=(4, -9), ha="left")
    ax.set_ylabel("peak memory (MB)")
    ax.set_title("memory", loc="left", fontsize=7)
    for a, lab in zip(axes, "abc"):
        S.panel_label(a, lab, dx=-0.32)
    _finish(fig, out, "fig_E10_scaling", D)


def render_fig_decision_toy(out: Path) -> None:
    D = _load("fig_decision_toy")
    d = D["data"]
    y = np.asarray(d["y"])
    n = y.size
    t = np.arange(n)
    m, sd = np.asarray(d["bayes_curve_mean"]), np.asarray(d["bayes_curve_sd"])
    fig, axes = plt.subplots(2, 1, figsize=(S.FULL_W, 3.0), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1], hspace=0.1))
    ax = axes[0]
    S.band(ax, t, m - 2 * sd, m + 2 * sd, S.CAT["steelblue"], alpha=0.18)
    ax.plot(t, y, "o", ms=2.6, color="black", mew=0)
    ax.step(t, d["true_mean"], where="mid", color=S.TRUTH, lw=1.0)
    ax.plot(t, m, color=S.CAT["steelblue"], lw=1.0)
    ax.step(t, d["map_curve"], where="mid", color=S.CAT["forestgreen"], lw=1.2)
    ax.set_ylabel(r"$y_r$")
    ax.text(0.01, 0.95, "truth", color=S.TRUTH, transform=ax.transAxes, va="top", fontsize=7)
    ax.text(0.01, 0.85, r"joint MAP", color=S.CAT["forestgreen"], transform=ax.transAxes, va="top", fontsize=7)
    ax.text(0.01, 0.75, r"Bayes mean $\pm 2$ sd", color=S.label_colour(S.CAT["steelblue"]), transform=ax.transAxes, va="top", fontsize=7)
    ax = axes[1]
    cuts = np.arange(1, n)
    ax.vlines(cuts - 0.5, 0, d["boundary_marginals_conditional"], color=S.CAT["steelblue"], lw=2.0)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel(r"$P(b_h{=}1\mid y,\hat k)$")
    ax.set_xlabel("observation index")
    rows = [("coordinatewise modes", d["coordinatewise_modes"], S.CAT["steelblue"], "v", 0.92),
            ("joint MAP", d["joint_map"], S.CAT["forestgreen"], "s", 0.78),
            ("largest posterior-mean steps", d["posterior_mean_steps"], S.CAT["goldenrod"], "D", 0.64),
            ("truth", d["true_cuts"], S.TRUTH, "|", 0.50)]
    for lab, pts, c, mk, yy in rows:
        ax.plot(np.asarray(pts) - 0.5, [yy] * len(pts), mk, ms=4, color=c, mfc="white" if mk != "|" else c, mew=0.9, ls="none")
        ax.text(1.005, yy, lab, color=S.label_colour(c), va="center", fontsize=6.5, transform=ax.get_yaxis_transform())
    ax.set_xlim(-0.8, n - 0.2)
    for a, lab in zip(axes, "ab"):
        S.panel_label(a, lab, dx=-0.08)
    _finish(fig, out, "fig_decision_toy", D)


def _cat_curves(ax, x, d, colour, *, lw=1.2, band=True, ls="-"):
    m = np.asarray(d["bayes_curve_mean"])
    if band and "bayes_curve_sd" in d:
        sd = np.asarray(d["bayes_curve_sd"])
        S.band(ax, x, m - 2 * sd, m + 2 * sd, colour, alpha=0.2)
    ax.step(x, d["map_curve"], where="mid", color=colour, lw=lw, ls=ls)


def render_fig_welllog(out: Path) -> None:
    D = _load("fig_welllog")
    y = np.asarray(D["y"])
    n = y.size
    x = np.arange(n)
    fig, axes = plt.subplots(3, 1, figsize=(S.FULL_W, 4.6), sharex=True, gridspec_kw=dict(height_ratios=[2, 2, 1], hspace=0.1))
    for ax, key, lab, c in ((axes[0], "gauss", "Gaussian, known variance", S.CAT["steelblue"]),
                            (axes[1], "nig", "Normal-inverse-gamma", S.CAT["forestgreen"])):
        d = D[key]
        ax.plot(x, y / 1e3, ",", color="black", alpha=0.5)
        dd = dict(d)
        dd["bayes_curve_mean"] = np.asarray(d["bayes_curve_mean"]) / 1e3
        dd["map_curve"] = np.asarray(d["map_curve"]) / 1e3
        if "bayes_curve_sd" in d:
            dd["bayes_curve_sd"] = np.asarray(d["bayes_curve_sd"]) / 1e3
        _cat_curves(ax, x, dd, c)
        k = len(d["map_boundaries"]) - 1
        ax.text(0.99, 0.95, rf"{lab}: $\hat k={k}$", transform=ax.transAxes, ha="right", va="top", fontsize=7, color=S.label_colour(c))
        ax.set_ylabel(r"response ($\times 10^3$)")
        ax.set_ylim(np.percentile(y, 0.2) / 1e3 - 3, np.percentile(y, 99.8) / 1e3 + 3)
    cuts = np.arange(1, n)
    axes[2].plot(cuts, D["gauss"]["boundary_marginals_mixed"], color=S.CAT["steelblue"], lw=0.6)
    axes[2].plot(cuts, D["nig"]["boundary_marginals_mixed"], color=S.CAT["forestgreen"], lw=0.6, alpha=0.8)
    axes[2].set_ylim(0, 1.02)
    axes[2].set_ylabel(r"$P(b_h{=}1\mid y)$")
    axes[2].set_xlabel("observation index")
    axes[2].set_xlim(0, n)
    for a, lab in zip(axes, "abc"):
        S.panel_label(a, lab, dx=-0.085)
    _finish(fig, out, "fig_welllog", D)


def render_fig_cgh(out: Path) -> None:
    D = _load("fig_cgh")
    d0 = D["subject0"]
    y0 = np.asarray(D.get("y0", []))
    n = len(d0["map_curve"])
    x = np.arange(n)
    fig = plt.figure(figsize=(S.FULL_W, 4.6))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.8, 0.9, 1.7], hspace=0.12)
    ax0 = fig.add_subplot(gs[0])
    if y0.size:
        ax0.plot(x, y0, "o", ms=0.8, color="black", alpha=0.35, mew=0)
    _cat_curves(ax0, x, d0, S.CAT["steelblue"])
    ax0.set_ylabel(r"$\log_2$ ratio, subject 1")
    ax1 = fig.add_subplot(gs[1], sharex=ax0)
    ax1.plot(np.arange(1, n), d0["boundary_marginals_mixed"], color=S.CAT["steelblue"], lw=0.6)
    ax1.set_ylim(0, 1.02)
    ax1.set_ylabel(r"$P(b_h{=}1\mid y)$")
    ax2 = fig.add_subplot(gs[2], sharex=ax0)
    u = D["union"]
    per = u["per_subject"]
    for s, p in enumerate(per):
        b = np.asarray(p["map_boundaries"][1:-1])
        ax2.plot(b, np.full(b.size, s + 1), "|", ms=2.2, color="black", mew=0.5)
    pooled = np.asarray(D["pooled"]["map_boundaries"][1:-1])
    for b in pooled:
        ax2.axvline(b, color=S.CAT["steelblue"], lw=0.45, alpha=0.55, zorder=0)
    ax2.set_ylim(len(per) + 1, 0)
    ax2.set_yticks([1, 10, 20, 30, 40])
    ax2.set_ylabel("subject")
    ax2.set_xlabel("probe index")
    ax2.set_xlim(0, n)
    ax2.text(0.99, 1.02, "lines: common-partition MAP boundaries; ticks: per-subject MAP boundaries", color=S.GUIDE_TEXT,
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=6.5)
    for a in (ax0, ax1):
        a.tick_params(labelbottom=False)
    for a, lab in zip((ax0, ax1, ax2), "abc"):
        S.panel_label(a, lab, dx=-0.085)
    _finish(fig, out, "fig_cgh", D)


def render_fig_methylation(out: Path) -> None:
    D = _load("fig_methylation")
    pos = np.asarray(D["position"], float)
    frac = np.asarray(D["fraction"])
    cov = np.asarray(D["coverage"])
    n = frac.size
    idx = np.arange(n)
    big = np.where(np.diff(pos) > 1e5)[0]  # gaps between CpGs wider than 100 kb
    models = (("binomial", "Binomial", S.CAT["steelblue"], 0.7), ("betabinomial", "beta-binomial", S.CAT["forestgreen"], 1.3),
              ("beta", "Beta response", S.CAT["goldenrod"], 0.7))
    fig = plt.figure(figsize=(S.FULL_W, 5.0))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.5, 1.5, 0.8], hspace=0.32)
    sz = 0.5 + 3.0 * np.sqrt(cov / cov.max())
    # (a) whole sequence on the CpG index
    ax = fig.add_subplot(gs[0])
    ax.scatter(idx, frac, s=sz, color="black", alpha=0.3, lw=0)
    for key, lab, c, lw in (models[0], models[1]):
        m = D[key]
        ax.step(idx, m["map_curve"], where="mid", color=c, lw=lw)
    for g in big:
        ax.axvline(g + 0.5, color=S.GUIDE, lw=0.4, ls=(0, (2, 2)), zorder=0)
    lo, hi = 640, 1000
    ax.axvspan(lo, hi, color="0.9", zorder=-1, lw=0)
    ax.set_xlim(-5, n + 5)
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel("methylated fraction")
    ax.set_xlabel("CpG index (dashed: gap above 100 kb)")
    # (b) zoom with all three models
    axz = fig.add_subplot(gs[1])
    w = (idx >= lo) & (idx < hi)
    axz.scatter(idx[w], frac[w], s=sz[w] * 2.0, color="black", alpha=0.35, lw=0)
    mb = D["betabinomial"]
    if "bayes_curve_mean" in mb and "bayes_curve_sd" in mb:
        S.band(axz, idx[w], np.asarray(mb["bayes_curve_mean"])[w] - 2 * np.asarray(mb["bayes_curve_sd"])[w],
               np.asarray(mb["bayes_curve_mean"])[w] + 2 * np.asarray(mb["bayes_curve_sd"])[w], S.CAT["forestgreen"])
    for key, lab, c, lw in models:
        axz.step(idx[w], np.asarray(D[key]["map_curve"])[w], where="mid", color=c, lw=lw)
    for g in big:
        if lo <= g < hi:
            axz.axvline(g + 0.5, color=S.GUIDE, lw=0.4, ls=(0, (2, 2)), zorder=0)
    axz.set_xlim(lo, hi)
    axz.set_ylim(-0.03, 1.03)
    axz.set_ylabel("methylated fraction")
    axz.tick_params(labelbottom=False)
    # (c) boundary probabilities of the Binomial model under two partition priors (zoom window)
    axb = fig.add_subplot(gs[2], sharex=axz)
    for key, c, lw in (("binomial", S.CAT["steelblue"], 0.8), ("binomial_gap", "black", 0.6)):
        bm = np.asarray(D[key]["boundary_marginals_mixed"])
        cut = np.arange(1, n)
        ww = (cut >= lo) & (cut < hi)
        axb.plot(cut[ww], bm[ww], color=c, lw=lw)
    axb.set_ylim(0, 1.02)
    axb.set_xlim(lo, hi)
    axb.set_ylabel(r"$P(b_h{=}1\mid y)$")
    axb.set_xlabel("CpG index")
    h = [plt.Line2D([], [], color=c, lw=max(lw, 0.9), label=f"{lab} MAP") for _, lab, c, lw in models]
    h += [plt.Line2D([], [], color="black", lw=0.8, label="Binomial, gap-hazard prior (panel c)")]
    fig.legend(handles=h, loc="upper center", ncol=4, fontsize=6.5, bbox_to_anchor=(0.53, 0.995))
    for a, lab in zip((ax, axz, axb), "abc"):
        S.panel_label(a, lab, dx=-0.085)
    _finish(fig, out, "fig_methylation", D)


def render_fig_heldout(out: Path) -> None:
    D = _load("fig_heldout")
    sc = D["scores"]
    datasets = [("welllog", "well-log"), ("cgh", "CGH subject 1"), ("methylation", "methylation")]
    names = {"WL-G": "Gaussian,\nknown variance", "WL-NIG": "normal-\ninverse-gamma",
             "CGH-G1": r"Gaussian, $\sigma^2$", "CGH-G2": r"Gaussian, $2\sigma^2$", "CGH-G4": r"Gaussian, $4\sigma^2$",
             "CGH-NIG": "normal-\ninverse-gamma", "METH-BIN": "Binomial", "METH-BIN-GAP": "Binomial,\ngap hazard",
             "METH-BB": "beta-binomial"}
    fig, axes = plt.subplots(1, 3, figsize=(S.FULL_W, 2.4), gridspec_kw=dict(wspace=0.75))
    for ax, (ds, title) in zip(axes, datasets):
        # The Beta-response model scores proportions on a density scale, not counts; it is not drawn with them.
        models = [m for m in dict.fromkeys(r["model"] for r in sc if r["dataset"] == ds) if m != "METH-BETA"]
        for i, m in enumerate(models):
            v = np.array([r["mean_log_score"] for r in sc if r["dataset"] == ds and r["model"] == m])
            ax.plot(v, np.full(v.size, i) + np.linspace(-0.15, 0.15, v.size), "o", ms=2.2, mfc="white", mec="0.5", mew=0.6)
            se = v.std(ddof=1) / math.sqrt(v.size)
            ax.hlines(i, v.mean() - 1.96 * se, v.mean() + 1.96 * se, color=S.CAT["steelblue"], lw=1.0)
            ax.plot(v.mean(), i, "D", ms=3.5, color=S.CAT["steelblue"])
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([names.get(m, m) for m in models], fontsize=6.5)
        ax.set_ylim(len(models) - 0.5, -0.5)
        ax.set_title(title, loc="left")
        ax.set_xlabel("held-out log score per point")
    for a, lab in zip(axes, "abc"):
        S.panel_label(a, lab, dx=-0.62)
    _finish(fig, out, "fig_heldout", D)


RENDERERS = {k[len("render_"):]: v for k, v in globals().items() if k.startswith("render_fig")}


def sync_copies(out: Path) -> None:
    """Mirror generated trees into the book package and the website folder."""
    if out.resolve() != _paths.FIG_RESULTS.resolve():
        return
    _paths.sync_shared()
    _paths.SITE_FIGURES.mkdir(parents=True, exist_ok=True)
    current = {p.name for p in out.glob("*.png")}
    for p in out.glob("*.png"):
        shutil.copy2(p, _paths.SITE_FIGURES / p.name)
    for stale in _paths.SITE_FIGURES.glob("*.png"):
        if stale.name not in current:
            stale.unlink()  # the website folder mirrors the current figures only


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--outdir", type=Path, default=_paths.FIG_RESULTS)
    ap.add_argument("--no-sync", action="store_true")
    args = ap.parse_args()
    S.apply_style()
    names = list(RENDERERS) if args.all else args.only
    for name in names:
        if not (_DATA_DIR / f"{name}.json").exists():
            print(f"skip {name}: no extracted data")
            continue
        data = json.loads((_DATA_DIR / f"{name}.json").read_text())
        if "provenance" not in data:
            print(f"skip {name}: data file predates the provenance pipeline (artifact not extracted yet)")
            continue
        RENDERERS[name](args.outdir)
        print(f"rendered {name}")
    if not args.no_sync:
        sync_copies(args.outdir)


if __name__ == "__main__":
    main()
