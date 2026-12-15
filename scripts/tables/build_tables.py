"""Build result tables and number macros from archived artifacts.

Writes LaTeX tables to ``shared/tables/results/`` and the number macros to
``shared/generated/results_macros.tex`` of the paper package (mirrored into the
book). Every macro line carries a comment naming its artifact and field.
Tables or macros whose artifact is missing are skipped with a message.

Usage::

    python scripts/tables/build_tables.py
"""

from __future__ import annotations

import csv
import json
import warnings
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures"))
import _paths  # noqa: E402
from extract import CANONICAL, latest, read_csv  # noqa: E402

TAB = _paths.TAB_RESULTS
MACROS: list[tuple[str, str, str]] = []  # (name, value, source)


def rel(p: Path) -> str:
    return str(p.relative_to(_paths.ROOT))


def macro(name: str, value, source: str, fmt: str = "{}") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        value_s = r"\textrm{n/a}"
    elif fmt == "sci":
        value_s = sci(float(value), 1)
    else:
        value_s = fmt.format(value)
        if value_s.startswith("-") and value_s.lstrip("-").replace(".", "").strip("0") == "":
            value_s = value_s[1:]  # no "-0.000"
    MACROS.append((name, value_s, source))


def write(name: str, body: str) -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / f"{name}.tex").write_text(body)
    print(f"table {name}")


def _fmt(x, nd: int) -> str:
    s = f"{float(x):.{nd}f}"
    return s[1:] if s.startswith("-") and float(s) == 0.0 else s  # no "-0.000"


def f3(x) -> str:
    return _fmt(x, 3)


def ci(m, lo, hi, nd=3) -> str:
    return f"{_fmt(m, nd)} [{_fmt(lo, nd)}, {_fmt(hi, nd)}]"


# ---------------------------------------------------------------------------

def ex1() -> None:
    d = latest("EX-1")
    f = d / "example.json"
    e = json.loads(f.read_text())
    s = rel(f)
    macro("ExKmap", e["k_map"], s + ":k_map")
    macro("ExPostMeanK", e["posterior_mean_k"], s + ":posterior_mean_k", "{:.3f}")
    macro("ExLogEvidence", e["log_evidence"], s + ":log_evidence", "{:.2f}")
    macro("ExPkMap", max(e["k_posterior"]), s + ":max k_posterior", "{:.3f}")
    write("tab_gaussian_summary", rf"""\begin{{tabular}}{{lr}}\toprule
Quantity & Value\\\midrule
Modal segment count $\widehat k$ & {e['k_map']}\\
$p(\widehat k\mid y)$ & {max(e['k_posterior']):.3f}\\
Posterior mean $\mathbb{{E}}(k\mid y)$ & {e['posterior_mean_k']:.3f}\\
$\log p(y)$ & {e['log_evidence']:.2f}\\
Joint-MAP interior boundaries & {', '.join(str(b) for b in e['map_boundaries'][1:-1])}\\
\bottomrule\end{{tabular}}
""")


def e02() -> None:
    f = CANONICAL["E02"] / "metrics.csv"
    rows = read_csv(f)
    lab = {"gaussian": "Gaussian", "poisson": "Poisson", "binomial": "Binomial", "negbin": "Neg.\\ binomial", "beta_obs": "Beta response"}
    par = {"delta": r"\Delta", "q": "q", "p_mid": r"p_{\rm mid}", "mu_mid": r"\mu_{\rm mid}"}
    body = [r"\begin{tabular}{llrccc}\toprule",
            r"Family & Effect & $n$ & F1 at $\tau=3$ & $P(\widehat k=3)$ & Count MAE\\\midrule"]
    prev = None
    for r in rows:
        if prev and r["family"] != prev:
            body.append(r"\addlinespace")
        prev = r["family"]
        body.append(f"{lab[r['family']]} & ${par[r['param']]}={float(r['value']):g}$ & {r['n']} & "
                    f"{ci(r['mean_f1'], r['f1_ci_lo'], r['f1_ci_hi'])} & "
                    f"{ci(r['mean_count_exact'], r['count_exact_ci_lo'], r['count_exact_ci_hi'])} & "
                    f"{ci(r['mean_count_abs_error'], r['count_abs_error_ci_lo'], r['count_abs_error_ci_hi'], 2)}\\\\")
    body += [r"\bottomrule\end{tabular}", ""]
    write("tab_E02_recovery_body", "\n".join(body))


def e01() -> None:
    """Equal-mass calibration (the protocol's primary diagnostic) from the stored per-cut probabilities."""
    sys.path.insert(0, str(_paths.ROOT / "scripts"))
    from run_e01_gaussian_calibration import compute_calibration_curve

    d = latest("E01-R")
    cells = d / "cells"
    pools: dict = {}
    for line in (d / "run_log.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[1].startswith("cell_") and parts[1].endswith("_geometric_decay_log4"):
            kv = dict(x.split("=") for x in parts[2:5])
            if kv["k"] == "1":
                continue
            a = np.load(cells / f"{parts[1]}.npz")
            bm, z = pools.setdefault((kv["n"], kv["k"]), ([], []))
            bm.extend(list(a["bm_mixed"]))
            z.extend(list(a["truth"]))
    cal = {key: compute_calibration_curve(bm, z, n_bins=10, n_boot=1) for key, (bm, z) in pools.items()}
    src = rel(cells) + ": ten equal-mass bins of bm_mixed per (n, k*) stratum, prior 4^-(k-1)"
    macro("EoneEqMassEceMin", min(c["ece"] for c in cal.values()), src + ", min ece", "{:.4f}")
    macro("EoneEqMassEceMax", max(c["ece"] for c in cal.values()), src + ", max ece", "{:.4f}")
    macro("EoneEqMassNineBinMax", max(m for c in cal.values() for m in c["bin_mean_pred"][:9]), src + ", max mean prediction of the lower nine bins", "{:.3f}")
    f = d / "metrics.csv"
    rows = read_csv(f)
    s = rel(f)
    strong = [r for r in rows if r["k_true"] != "1" and float(r["delta"]) == 2.0 and r["prior"] == "geometric_decay_log4"]
    macro("EoneStrongFOneMin", min(float(r["mean_f1"]) for r in strong), s + ":min mean_f1 at delta=2, geometric 0.25", "{:.2f}")
    for r in rows:
        if r["prior"] == "uniform_true" and r["n"] == "512" and r["k_true"] == "6" and float(r["delta"]) == 0.5:
            macro("EoneUnifTrueExactWeakSix", float(r["mean_count_exact"]), s + ":uniform_true n512 k6 d0.5 mean_count_exact", "{:.2f}")
        if r["prior"] == "uniform" and r["n"] == "512" and r["k_true"] == "6" and float(r["delta"]) == 0.5:
            macro("EoneGeoHalfExactWeakSix", float(r["mean_count_exact"]), s + ":geometric_0.5 n512 k6 d0.5 mean_count_exact", "{:.2f}")


def e03p() -> None:
    d = latest("E03-P")
    if d is None:
        return
    pr = read_csv(d / "paired_differences.csv")
    lab = {"gap_hazard": "B gap hazard", "length_cohesion": "C span cohesion", "combined": "D combined", "poisson_gap": "E Poisson gap"}
    body = [r"\begin{tabular}{lrlcc}\toprule",
            r"Template & $G$ & Prior & $\Delta P(\text{boundary within }\pm3\text{ of gap})$ & $\Delta$F1 at $\tau=3$\\\midrule"]
    for tmpl in ("[60, 120]", "[60, 180]"):
        for G in ("1", "4", "16"):
            for p in lab:
                w = next(r for r in pr if r["true_template"] == tmpl and r["gap"] == G and r["prior"] == p and r["metric"] == "window_gap_pm3")
                f1 = next(r for r in pr if r["true_template"] == tmpl and r["gap"] == G and r["prior"] == p and r["metric"] == "f1")
                body.append(f"{tmpl.strip('[]').replace(', ', ',')} & {G} & {lab[p]} & "
                            f"{ci(w['mean_difference_vs_uniform'], w['ci_lo'], w['ci_hi'])} & "
                            f"{ci(f1['mean_difference_vs_uniform'], f1['ci_lo'], f1['ci_hi'])}\\\\")
            if G != "16":
                body.append(r"\addlinespace[2pt]")
        if tmpl == "[60, 120]":
            body.append(r"\midrule")
    body += [r"\bottomrule\end{tabular}", ""]
    write("tab_E03_paired", "\n".join(body))
    m = read_csv(d / "metrics.csv")
    s = rel(d / "metrics.csv")
    for p, key in (("uniform", "A"), ("gap_hazard", "B"), ("poisson_gap", "E")):
        r = next(r for r in m if r["prior"] == p and r["gap"] == "16" and r["true_template"] == "[60, 120]")
        macro(f"EthreeWin{key}GsixteenTrue", float(r["mean_window_gap_pm3"]), s + f":{p} G16 [60,120] mean_window_gap_pm3", "{:.3f}")
        r = next(r for r in m if r["prior"] == p and r["gap"] == "16" and r["true_template"] == "[60, 180]")
        macro(f"EthreeWin{key}GsixteenFalse", float(r["mean_window_gap_pm3"]), s + f":{p} G16 [60,180] mean_window_gap_pm3", "{:.3f}")
        macro(f"EthreeFone{key}GsixteenFalse", float(r["mean_f1"]), s + f":{p} G16 [60,180] mean_f1", "{:.3f}")
        r = next(r for r in m if r["prior"] == p and r["gap"] == "16" and r["true_template"] == "[60, 120]")
        macro(f"EthreeFone{key}GsixteenTrue", float(r["mean_f1"]), s + f":{p} G16 [60,120] mean_f1", "{:.3f}")
    sp = rel(d / "paired_differences.csv")
    for prior, key in (("gap_hazard", "B"), ("length_cohesion", "C"), ("combined", "D"), ("poisson_gap", "E")):
        for tmpl, tt in (("[60, 120]", "True"), ("[60, 180]", "False")):
            for metric, mt in (("window_gap_pm3", "Win"), ("f1", "Fone")):
                r = next(r for r in pr if r["true_template"] == tmpl and r["gap"] == "16" and r["prior"] == prior and r["metric"] == metric)
                base = f"EthreeD{mt}{key}Gsixteen{tt}"
                src = sp + f":{prior} G16 {tmpl} {metric}"
                macro(base, float(r["mean_difference_vs_uniform"]), src + " mean_difference_vs_uniform", "{:.3f}")
                macro(base + "Lo", float(r["ci_lo"]), src + " ci_lo", "{:.3f}")
                macro(base + "Hi", float(r["ci_hi"]), src + " ci_hi", "{:.3f}")
    g1 = [abs(float(r["mean_difference_vs_uniform"])) for r in pr if r["gap"] == "1" and r["prior"] in ("gap_hazard", "poisson_gap")]
    macro("EthreeGoneMaxAbsDiff", max(g1), sp + ": max |mean difference| of B and E at G=1", "sci")


def e04r() -> None:
    d = latest("E04-R")
    if d is None:
        return
    rows = read_csv(d / "metrics.csv")
    s = rel(d / "metrics.csv")
    body = [r"\begin{tabular}{rrccccc}\toprule",
            r"$f$ & $S$ & pooled vs common & pooled vs own & pooled vs union & known-group oracle & independent\\\midrule"]
    for r in sorted(rows, key=lambda r: (float(r["nonshared_fraction"]), int(r["S"]))):
        body.append(f"{float(r['nonshared_fraction']):g} & {r['S']} & {f3(r['mean_pooled_f1'])} & {f3(r['mean_pooled_own_f1'])} & "
                    f"{f3(r['mean_pooled_union_f1'])} & {f3(r['mean_oracle_f1'])} & {f3(r['mean_indep_f1'])}\\\\")
    body += [r"\bottomrule\end{tabular}", ""]
    write("tab_E04_replay", "\n".join(body))
    for r in rows:
        if r["S"] == "64" and float(r["nonshared_fraction"]) == 0.5:
            macro("EfourOwnSsixtyfourHalf", float(r["mean_pooled_own_f1"]), s + ":S64 f0.5 mean_pooled_own_f1", "{:.3f}")
            macro("EfourOracleSsixtyfourHalf", float(r["mean_oracle_f1"]), s + ":S64 f0.5 mean_oracle_f1", "{:.3f}")
            macro("EfourIndepSsixtyfourHalf", float(r["mean_indep_f1"]), s + ":S64 f0.5 mean_indep_f1", "{:.3f}")
            macro("EfourUnionSsixtyfourHalf", float(r["mean_pooled_union_f1"]), s + ":S64 f0.5 mean_pooled_union_f1", "{:.3f}")
        if r["S"] == "64" and float(r["nonshared_fraction"]) == 0.0:
            macro("EfourPooledSsixtyfourZero", float(r["mean_pooled_f1"]), s + ":S64 f0 mean_pooled_f1", "{:.3f}")
        if r["S"] == "1" and float(r["nonshared_fraction"]) == 0.0:
            macro("EfourPooledSoneZero", float(r["mean_pooled_f1"]), s + ":S1 f0 mean_pooled_f1", "{:.3f}")
        if r["S"] == "1" and float(r["nonshared_fraction"]) == 0.5:
            macro("EfourCommonSoneHalf", float(r["mean_pooled_f1"]), s + ":S1 f0.5 mean_pooled_f1", "{:.3f}")
            macro("EfourOwnSoneHalf", float(r["mean_pooled_own_f1"]), s + ":S1 f0.5 mean_pooled_own_f1", "{:.3f}")
    het = [r for r in rows if float(r["nonshared_fraction"]) > 0 and int(r["S"]) >= 4]
    het16 = [r for r in het if int(r["S"]) >= 16]
    col = lambda rs, c: [float(r[c]) for r in rs]
    if het:
        macro("EfourUnionHetMin", min(col(het, "mean_pooled_union_f1")), s + ": min mean_pooled_union_f1, f>0, S>=4", "{:.2f}")
        macro("EfourUnionHetMax", max(col(het, "mean_pooled_union_f1")), s + ": max mean_pooled_union_f1, f>0, S>=4", "{:.2f}")
        macro("EfourOracleHetMin", min(col(het, "mean_oracle_f1")), s + ": min mean_oracle_f1, f>0, S>=4", "{:.2f}")
    if het16:
        both = col(het16, "mean_pooled_f1") + col(het16, "mean_pooled_own_f1")
        macro("EfourPlateauMin", min(both), s + ": min of mean_pooled_f1 and mean_pooled_own_f1, f>0, S>=16", "{:.3f}")
        macro("EfourPlateauMax", max(both), s + ": max of mean_pooled_f1 and mean_pooled_own_f1, f>0, S>=16", "{:.3f}")
    ind = col(rows, "mean_indep_f1")
    macro("EfourIndepMin", min(ind), s + ": min mean_indep_f1", "{:.2f}")
    macro("EfourIndepMax", max(ind), s + ": max mean_indep_f1", "{:.2f}")


def e06r() -> None:
    d = latest("E06-R")
    if d is None:
        return
    rows = read_csv(d / "metrics.csv")
    fid = read_csv(d / "fidelity.csv")
    s, sf = rel(d / "metrics.csv"), rel(d / "fidelity.csv")
    meths = (("la", "laplace", "Laplace"), ("jj", "jj", "Jaakkola--Jordan"), ("ep", "ep", "EP"))
    body = [r"\begin{tabular}{lcccccc}\toprule",
            r" & \multicolumn{2}{c}{block $|\hat\ell-\ell|$ (nats)} & \multicolumn{4}{c}{segmentation, 100 sequences}\\\cmidrule(lr){2-3}\cmidrule(lr){4-7}",
            r"Method & median & max & mean TV of $p(k\mid y)$ & MAP agrees & mean $E_{\hat k}$ & bound held\\\midrule"]
    for short, long, lab in meths:
        a = np.array([abs(float(r[f"{short}_signed_err"])) for r in rows])
        fsub = [r for r in fid if r["method"] == long]
        tv = np.mean([float(r["tv_pk"]) for r in fsub])
        agree = np.mean([r["map_equal"] == "True" for r in fsub])
        cert = np.mean([float(r["certificate_E_kref"]) for r in fsub])
        held = np.mean([r["certificate_holds"] == "True" for r in fsub])
        body.append(f"{lab} & {np.median(a):.3f} & {a.max():.3f} & {tv:.4f} & {agree:.2f} & {cert:.3f} & {held:.2f}\\\\")
        key = {"la": "La", "jj": "Jj", "ep": "Ep"}[short]
        macro(f"Esix{key}MedianErr", float(np.median(a)), s + f":median |{short}_signed_err|", "{:.3f}")
        macro(f"Esix{key}MaxErr", float(a.max()), s + f":max |{short}_signed_err|", "{:.3f}")
        macro(f"Esix{key}MeanTV", float(tv), sf + f":{long} mean tv_pk", "{:.4f}")
        macro(f"Esix{key}MapAgree", int(round(100 * agree)), sf + f":{long} map_equal count of 100")
        macro(f"Esix{key}CertHeld", float(held), sf + f":{long} certificate_holds rate", "{:.2f}")
    jj_viol = sum(1 for r in rows if r.get("jj_lb_ok") == "False")
    macro("EsixJjViolations", jj_viol, s + ":count jj_lb_ok False")
    macro("EsixNBlocks", len(rows), s + ":rows")
    body += [r"\bottomrule\end{tabular}", ""]
    write("tab_E06_corrected", "\n".join(body))


def e09() -> None:
    dr = latest("E09-R")
    if dr is None:
        return
    m = json.loads((dr / "metrics.json").read_text())
    s = rel(dr / "metrics.json")
    rows = m["rows"]
    lab = {"welllog-full": "Well-log", "welllog-stride8": "Well-log, every 8th", "cgh-single_subject0": "CGH subject 1",
           "cgh-pooled": "CGH, 43 subjects pooled", "methylation-full": "Methylation (Beta response)"}
    plab = {"geometric_decay_log4": r"$4^{-(k-1)}$", "uniform": "uniform"}
    body = [r"\begin{tabular}{llrrrrl}\toprule",
            r"Data & $p(k)$ & min.\ length & final $k_{\max}$ & $\widehat k$ & $P(k_{\max}\mid y)$ & status\\\midrule"]
    for fam in m["families"]:
        parts = fam["family"].split("-")
        key = "-".join(parts[:2])
        prior = "-".join(parts[2:-1])
        r = next(r for r in rows if r["family"] == fam["family"] and r["k_max"] == fam["final_k_max"])
        status = "truncated at $n/4$" if fam["truncated_at_ceiling"] else "resolved"
        body.append(f"{lab.get(key, key)} & {plab.get(prior, prior)} & {r['min_seg_len']} & {fam['final_k_max']} & {fam['k_map']} & "
                    f"${sci(fam['p_k_kmax'], 1)}$ & {status}\\\\")
        tags = {"welllog-full": "Wl", "welllog-stride8": "WlStride", "cgh-pooled": "CghPool",
                "cgh-single_subject0": "CghOne", "methylation-full": "Meth"}
        mins = {1: "", 5: "MinFive", 10: "MinTen"}
        tag = tags.get(key, key) + ("Unif" if prior == "uniform" else "Geo") + mins.get(int(r["min_seg_len"]), "")
        macro(f"EnineR{tag}Kmap", fam["k_map"], s + f":families[{fam['family']}].k_map")
        macro(f"EnineR{tag}Kmax", fam["final_k_max"], s + f":families[{fam['family']}].final_k_max")
        macro(f"EnineR{tag}Pkmax", sci(fam["p_k_kmax"], 1), s + f":families[{fam['family']}].p_k_kmax")
    body += [r"\bottomrule\end{tabular}", ""]
    write("tab_real_corrected", "\n".join(body))

    dx = latest("E09-X")
    if dx is None:
        return
    x = json.loads((dx / "metrics.json").read_text())
    sx = rel(dx / "metrics.json")
    nice = {"WL-G": "Gaussian, known variance", "WL-NIG": "Normal-inverse-gamma", "CGH-G1": r"Gaussian, $\sigma^2$",
            "CGH-G2": r"Gaussian, $2\sigma^2$", "CGH-G4": r"Gaussian, $4\sigma^2$", "CGH-NIG": "Normal-inverse-gamma",
            "METH-BIN": "Binomial, index-uniform", "METH-BIN-GAP": "Binomial, gap hazard",
            "METH-BB": "Beta-binomial", "METH-BETA": "Beta response"}
    body = [r"\begin{tabular}{llrrrr}\toprule",
            r"Data & Model & final $k_{\max}$ & $\widehat k$ & $P(k_{\max}\mid y)$ & $\log p(y)$\\\midrule"]
    prev = None
    for model, fr in x["final"].items():
        ds = {"welllog": "Well-log", "cgh": "CGH subject 1", "methylation": "Methylation"}[fr["dataset"]]
        if prev and ds != prev:
            body.append(r"\addlinespace")
        prev = ds
        body.append(f"{ds} & {nice[model]} & {fr['k_max']}{'$^\\dagger$' if fr['truncated_at_ceiling'] else ''} & {fr['k_map']} & "
                    f"${sci(fr['p_k_kmax'], 1)}$ & {fr['log_evidence']:.1f}\\\\")
        tag = XTAG[model]
        macro(f"EnineX{tag}Kmap", fr["k_map"], sx + f":final[{model}].k_map")
        macro(f"EnineX{tag}LogEv", fr["log_evidence"], sx + f":final[{model}].log_evidence", "{:.1f}")
        if model == "METH-BB":
            macro("EnineXPhi", fr["phi"], sx + ":final[METH-BB].phi", "{:g}")
    body += [r"\bottomrule\end{tabular}", ""]
    write("tab_real_models", "\n".join(body))
    u = x["cgh_pooled_vs_union"]
    if u.get("per_subject_f1_vs_pooled"):
        f13 = np.array(u["per_subject_f1_vs_pooled"]["tau3"])
        macro("CghUnionSize", u["union_size"], sx + ":cgh_pooled_vs_union.union_size")
        macro("CghPooledInterior", len(u["pooled_map_interior"]), sx + ":len(pooled_map_interior)")
        macro("CghSubjFOneMedian", float(np.median(f13)), sx + ":median per_subject_f1_vs_pooled.tau3", "{:.2f}")
        ks = [p["k_map"] for p in u["per_subject"]]
        macro("CghSubjKmin", min(ks), sx + ":min per-subject k_map")
        macro("CghSubjKmax", max(ks), sx + ":max per-subject k_map")
        macro("CghSubjKmedian", int(np.median(ks)), sx + ":median per-subject k_map")
        kk = u["k_max_per_subject"]
        macro("CghSubjKcap", kk, sx + ":k_max_per_subject")
        macro("CghSubjTrunc", sum(p["k_map"] == kk or p.get("p_k_kmax", 0) >= 0.01 for p in u["per_subject"]),
              sx + ":subjects with k_map = k_max or P(k_max|y) >= 0.01")
        macro("CghSubjN", len(ks), sx + ":subjects")
    for model, fr in x["final"].items():
        f = dx / fr["npz"]
        if f.exists():
            L = np.diff(np.load(f)["map_boundaries"])
            macro(f"EnineX{XTAG[model]}Short", int((L <= 2).sum()), rel(f) + ": MAP segments of at most two observations")
    fb, fg = x["final"]["METH-BIN"], x["final"]["METH-BIN-GAP"]
    macro("MethGapLogBF", fb["log_evidence"] - fg["log_evidence"], sx + ": log_evidence METH-BIN minus METH-BIN-GAP", "{:.1f}")


XTAG = {"WL-G": "WlG", "WL-NIG": "WlNig", "CGH-G1": "CghGOne", "CGH-G2": "CghGTwo", "CGH-G4": "CghGFour",
        "CGH-NIG": "CghNig", "METH-BIN": "MethBin", "METH-BIN-GAP": "MethBinGap", "METH-BB": "MethBb", "METH-BETA": "MethBeta"}


def e09c() -> None:
    d = latest("E09-C")
    if d is None:
        return
    m = json.loads((d / "metrics.json").read_text())
    s = rel(d / "metrics.json")
    body = [r"\begin{tabular}{llrccc r}\toprule",
            r"Data & Method & boundaries & F1, $\tau=0$ & F1, $\tau=3$ & F1, $\tau=10$ & Hausdorff\\\midrule"]
    lab = {"welllog_full": "Well-log", "welllog_stride8": "Well-log, every 8th", "cgh_subject0": "CGH subject 1"}
    for ds, r in m.items():
        body.append(f"{lab[ds]} & \\BayesBreak{{}} MAP & {len(r['bayesbreak_map'])} & --- & --- & --- & ---\\\\")
        for meth, v in r["methods"].items():
            if v.get("boundaries") is None:
                continue
            body.append(f" & {meth} & {v['n_boundaries']} & {v['f1_tau0']:.2f} & {v['f1_tau3']:.2f} & {v['f1_tau10']:.2f} & {v['hausdorff']:.0f}\\\\")
        body.append(r"\addlinespace")
        dtag = {"welllog_full": "Wl", "welllog_stride8": "WlStride", "cgh_subject0": "Cgh"}[ds]
        macro(f"Comp{dtag}BbN", len(r["bayesbreak_map"]), s + f":{ds} len(bayesbreak_map)")
        for meth, mtag in (("PELT-BIC", "PeltBic"), ("PELT-MBIC", "PeltMbic"), ("BinSeg-matched", "Binseg"),
                           ("Dynp-matched", "Dynp"), ("CBS", "Cbs"), ("SMUCE", "Smuce")):
            v = r["methods"].get(meth, {})
            if v.get("boundaries") is None:
                continue
            macro(f"Comp{dtag}{mtag}N", v["n_boundaries"], s + f":{ds} {meth} n_boundaries")
            macro(f"Comp{dtag}{mtag}FOne", v["f1_tau3"], s + f":{ds} {meth} f1_tau3", "{:.2f}")
    body[-1:] = [r"\bottomrule\end{tabular}", ""]
    write("tab_comparators", "\n".join(body).replace("---", "--"))


def e08m() -> None:
    d = latest("E08-M")
    if d is None or not (d / "paired_differences.json").exists():
        return
    pairs = json.loads((d / "paired_differences.json").read_text())
    scores = json.loads((d / "scores.json").read_text())
    s = rel(d / "paired_differences.json")
    nice = {"WL-G": "Gaussian, known variance", "WL-NIG": "normal-inverse-gamma",
            "CGH-G1": r"Gaussian, $\sigma^2$", "CGH-G2": r"Gaussian, $2\sigma^2$", "CGH-G4": r"Gaussian, $4\sigma^2$",
            "CGH-NIG": "normal-inverse-gamma", "METH-BIN": "Binomial, index-uniform",
            "METH-BIN-GAP": "Binomial, gap hazard", "METH-BB": "beta-binomial", "METH-BETA": "Beta response"}
    # The Beta-response model scores proportions on a density scale; it is not compared with count models.
    keep = [p for p in pairs if not ({"METH-BETA"} & {p["model_a"], p["model_b"]})]
    def block_diffs(p):
        sa = {r["split"]: r["log_score"] for r in scores if r["model"] == p["model_a"]}
        sb = {r["split"]: r["log_score"] for r in scores if r["model"] == p["model_b"]}
        return np.array([sa[k] - sb[k] for k in sorted(sa) if k in sb])
    body = [r"\begin{tabular}{lllrrr}\toprule",
            r"Data & Model $A$ & Model $B$ & mean $A-B$ (SE) & median $A-B$ & blocks $A>B$\\\midrule"]
    last = None
    for p in keep:
        ds = {"welllog": "Well-log", "cgh": "CGH subject 1", "methylation": "Methylation"}[p["dataset"]]
        if last is not None and ds != last:
            body.append(r"\addlinespace")
        last = ds
        dd = block_diffs(p)
        body.append(f"{ds} & {nice[p['model_a']]} & {nice[p['model_b']]} & {p['mean_difference']:.1f} ({p['se']:.1f}) & "
                    f"{np.median(dd):.1f} & {p['n_splits_a_better']} of {p['n_splits']}\\\\")
    body += [r"\bottomrule\end{tabular}", ""]
    write("tab_heldout_pairs", "\n".join(body))
    for p in keep:
        tag = XTAG.get(p["model_a"], p["model_a"]) + "Vs" + XTAG.get(p["model_b"], p["model_b"])
        dd = block_diffs(p)
        macro(f"Heldout{tag}", p["mean_difference"], s + f":{p['model_a']} vs {p['model_b']} mean_difference", "{:.1f}")
        macro(f"Heldout{tag}Se", p["se"], s + f":{p['model_a']} vs {p['model_b']} se", "{:.1f}")
        macro(f"Heldout{tag}Median", float(np.median(dd)), rel(d / "scores.json") + f": median per-block difference {p['model_a']} - {p['model_b']}", "{:.1f}")
        macro(f"Heldout{tag}Won", p["n_splits_a_better"], s + f":{p['model_a']} vs {p['model_b']} n_splits_a_better")
        macro(f"Heldout{tag}N", p["n_splits"], s + f":{p['model_a']} vs {p['model_b']} n_splits")
        macro(f"Heldout{tag}WonB", int((dd < 0).sum()), rel(d / "scores.json") + f": blocks where {p['model_b']} scored higher")
        macro(f"Heldout{tag}Ties", int((dd == 0).sum()), rel(d / "scores.json") + f": blocks with equal scores")
    pits = [v for r in scores if "pit" in r for v in r["pit"]]
    if pits:
        for model in sorted({r["model"] for r in scores if "pit" in r}):
            pm = [v for r in scores if r["model"] == model and "pit" in r for v in r["pit"]]
            bins = np.histogram(pm, bins=10, range=(0, 1))[0] / max(1, len(pm))
            macro(f"HeldoutPit{XTAG.get(model, model)}MaxBin", float(bins.max()), rel(d / "scores.json") + f":{model} largest PIT decile share", "{:.2f}")
            macro(f"HeldoutPit{XTAG.get(model, model)}MinBin", float(bins.min()), rel(d / "scores.json") + f":{model} smallest PIT decile share", "{:.2f}")


def _e01_rows():
    d = latest("E01-R")
    return read_csv(d / "metrics.csv"), d / "metrics.csv"


def _e01_bias(metrics_file: Path, r: dict):
    """Mean signed count error from the E01-R per-cell arrays, when present."""
    log = metrics_file.parent / "run_log.txt"
    if not log.exists():
        return None
    f = None
    for line in log.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[1].startswith("cell_") and parts[1].endswith("_" + r["prior"]):
            kv = dict(x.split("=") for x in parts[2:5])
            if (kv["n"] == r["n"] and kv["k"] == r["k_true"] and float(kv["delta"]) == float(r["delta"])):
                f = metrics_file.parent / "cells" / f"{parts[1]}.npz"
    if f is None or not f.exists():
        return None
    a = np.load(f)
    return float(np.mean(a["k_map"]) - int(r["k_true"]))


E01_PRIOR = {"geometric_decay_log4": r"$4^{-(k-1)}$", "uniform": r"$2^{-(k-1)}$", "uniform_true": "uniform"}


def e01_tables() -> None:
    rows, f = _e01_rows()
    s = rel(f)
    body = [r"\begin{tabular}{rrrccccc}\toprule",
            r"$n$ & $k^\ast$ & $\Delta/\sigma$ & F1 at $\tau=3$ & $P(k=k^\ast\mid y)$ & count MAE & Brier & signal MSE\\\midrule"]
    prim = [r for r in rows if r["ablation"] == "False" and r["prior"] == "geometric_decay_log4"]
    prim.sort(key=lambda r: (int(r["n"]), int(r["k_true"]), float(r["delta"])))
    prev = None
    for r in prim:
        if prev and r["n"] != prev:
            body.append(r"\midrule")
        prev = r["n"]
        if r["k_true"] == "1":
            f1 = f"FP ${float(r['mean_n_false_at_3']):.2f}$"
        else:
            f1 = ci(r["mean_f1"], r["f1_ci_lo"], r["f1_ci_hi"])
        body.append(f"{r['n']} & {r['k_true']} & {float(r['delta']):g} & {f1} & "
                    f"{ci(r['mean_p_k_true_given_y'], r['p_k_true_given_y_ci_lo'], r['p_k_true_given_y_ci_hi'])} & "
                    f"{float(r['mean_count_abs_error']):.2f} & {float(r['mean_brier']):.4f} & {float(r['mean_signal_mse']):.3f}\\\\")
    body += [r"\bottomrule\end{tabular}", ""]
    write("tab_E01_primary", "\n".join(body))
    # prior ablation: the four ablation cells under each count prior
    abl = [r for r in rows if r["ablation"] == "True" or (r["prior"] == "geometric_decay_log4" and r["k_true"] != "1"
                                                         and float(r["delta"]) in (0.5, 2.0))]
    body = [r"\begin{tabular}{rrrlcccc}\toprule",
            r"$n$ & $k^\ast$ & $\Delta/\sigma$ & $p(k)$ & F1 at $\tau=3$ & $\widehat k=k^\ast$ & $P(k=k^\ast\mid y)$ & mean $\widehat k-k^\ast$\\\midrule"]
    keys = sorted({(int(r["n"]), int(r["k_true"]), float(r["delta"])) for r in abl if r["ablation"] == "True"})
    for i, (n, k, dl) in enumerate(keys):
        for pr in ("geometric_decay_log4", "uniform", "uniform_true"):
            r = next((r for r in abl if int(r["n"]) == n and int(r["k_true"]) == k and float(r["delta"]) == dl and r["prior"] == pr), None)
            if r is None:
                continue
            bias = _e01_bias(f, r)
            bias = f"{bias:+.2f}" if bias is not None else "--"
            body.append(f"{n} & {k} & {dl:g} & {E01_PRIOR[pr]} & {ci(r['mean_f1'], r['f1_ci_lo'], r['f1_ci_hi'])} & "
                        f"{float(r['mean_count_exact']):.2f} & {float(r['mean_p_k_true_given_y']):.3f} & {bias}\\\\")
        if i < len(keys) - 1:
            body.append(r"\addlinespace[2pt]")
    body += [r"\bottomrule\end{tabular}", ""]
    write("tab_E01_ablation", "\n".join(body))
    d = latest("E01-R")
    if d is not None and (d / "run_log.txt").exists():
        info = {}
        for line in (d / "run_log.txt").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 5 and parts[1].startswith("cell_") and parts[1].endswith("_geometric_decay_log4"):
                info[parts[1]] = dict(x.split("=") for x in parts[2:5])
        tot = weak = 0
        for tag, kv in info.items():
            a = np.load(d / "cells" / f"{tag}.npz")
            hit = int((a["truth"] & (a["bm_mixed"] < 1e-3)).sum())
            tot += hit
            weak += hit if float(kv["delta"]) == 0.5 else 0
        src = rel(d / "cells") + ": generating boundaries with mixed boundary probability below 1e-3 (primary prior)"
        macro("EoneMissTotal", tot, src)
        macro("EoneMissWeak", weak, src + ", in cells with delta = 0.5")
    cal = _paths.FIG_DATA / "fig_E01_calibration.json"
    if cal.exists():
        c = json.loads(cal.read_text())
        sc = rel(cal)
        macro("EoneEceMarginal", c["ece_marginal"], sc + ":ece_marginal", "{:.4f}")
        macro("EoneEceWindow", c["ece_window"], sc + ":ece_window", "{:.4f}")
        macro("EoneNCuts", f"{c['n_cuts']:,}".replace(",", "{,}"), sc + ":n_cuts")
    for pr, tag in (("geometric_decay_log4", "GeoQ"), ("uniform", "GeoH"), ("uniform_true", "Unif")):
        for (n, k, dl) in keys:
            r = next((r for r in abl if int(r["n"]) == n and int(r["k_true"]) == k and float(r["delta"]) == dl and r["prior"] == pr), None)
            if r is None:
                continue
            nm = f"Eone{tag}N{ {256: 'two', 512: 'five'}[n] }K{ {3: 'three', 6: 'six'}[k] }D{ {0.5: 'half', 2.0: 'two'}[dl] }"
            nm = nm.replace(" ", "")
            macro(nm + "FOne", float(r["mean_f1"]), s + f":{pr} n{n} k{k} d{dl} mean_f1", "{:.3f}")
            macro(nm + "Exact", float(r["mean_count_exact"]), s + f":{pr} n{n} k{k} d{dl} mean_count_exact", "{:.2f}")
            b = _e01_bias(f, r)
            if b is not None:
                macro(nm + "Bias", b, rel(f.parent / "cells") + f":{pr} n{n} k{k} d{dl} mean k_map - k_true", "{:+.2f}")
    prim2 = [r for r in rows if r["ablation"] == "False" and r["prior"] == "geometric_decay_log4" and float(r["delta"]) == 2.0
             and r["k_true"] != "1"]
    macro("EoneStrongExactMin", min(float(r["mean_count_exact"]) for r in prim2), s + ": min mean_count_exact at delta=2, primary", "{:.2f}")
    weak6 = [r for r in abl if r["k_true"] == "6" and float(r["delta"]) == 0.5]
    macro("EoneWeakSixExactMax", max(float(r["mean_count_exact"]) for r in weak6), s + ": max mean_count_exact, k=6, delta=0.5, all priors", "{:.2f}")


def e05() -> None:
    f = CANONICAL["E05"] / "metrics.csv"
    rows = read_csv(f)
    body = [r"\begin{tabular}{rrrccc}\toprule",
            r"$G$ & $S$ & $\Delta$ & accuracy & ARI & duplicate templates\\\midrule"]
    prev = None
    for r in sorted(rows, key=lambda r: (int(r["G"]), int(r["S"]), float(r["Delta"]))):
        if prev and r["G"] != prev:
            body.append(r"\midrule")
        prev = r["G"]
        ari = "--" if r["G"] == "1" else ci(r["mean_ari"], r["ari_ci_lo"], r["ari_ci_hi"])
        body.append(f"{r['G']} & {r['S']} & {float(r['Delta']):g} & {ci(r['mean_accuracy'], r['accuracy_ci_lo'], r['accuracy_ci_hi'])} & "
                    f"{ari} & {float(r['mean_has_duplicate_templates']):.2f}\\\\")
    body += [r"\bottomrule\end{tabular}", ""]
    write("tab_E05_body", "\n".join(body))
    macro("EfiveMonFail", sum(int(r["n_monotone_failures"]) for r in rows), rel(f) + ":sum n_monotone_failures")


def e07() -> None:
    f = CANONICAL["E07"] / "metrics.csv"
    rows = read_csv(f)
    reps = read_csv(CANONICAL["E07"] / "replicates.csv")
    dlab = {"gaussian_reference": "Gaussian", "student_t3": "Student $t_3$", "negbin_overdispersed": "Neg.\\ binomial",
            "betabinomial_overdispersed": "Beta-binomial", "overdispersed_poisson": "Neg.\\ binomial",
            "beta_binomial": "Beta-binomial"}
    flab = {"gaussian": "Gaussian", "poisson": "Poisson", "negbin": "Neg.\\ binomial", "binomial": "Binomial"}
    mlab = {"none": "none", "mcar_10": "MCAR 10\\%", "mcar_30": "MCAR 30\\%", "contiguous_block": "block of 38", "single_block_15": "block of 38"}
    body = [r"\begin{tabular}{lllcccc}\toprule",
            r"Data & Fitted model & Missing & F1 at $\tau=3$ & $\widehat k=k^\ast$ & $P(k=k^\ast\mid y)$ & mean $\widehat k-k^\ast$\\\midrule"]
    prev = None
    for r in rows:
        key = (r["data_family"], r["fit_family"])
        if prev and key != prev:
            body.append(r"\addlinespace[2pt]")
        prev = key
        sub = [float(x["k_map"]) - 3 for x in reps if x["cell_index"] == r["cell_index"] and x["fit_failed"] in ("False", "")]
        dag = "" if r["is_correct"] == "True" else r"$^\dagger$"
        body.append(f"{dlab.get(r['data_family'], r['data_family'])} & {flab.get(r['fit_family'], r['fit_family'])}{dag} & "
                    f"{mlab.get(r['missingness'], r['missingness'])} & {ci(r['mean_f1'], r['ci_lo_f1'], r['ci_hi_f1'])} & "
                    f"{float(r['mean_count_exact']):.2f} & {float(r['mean_p_k_true']):.3f} & {np.mean(sub):+.2f}\\\\")
    body += [r"\bottomrule\end{tabular}", ""]
    write("tab_E07_body", "\n".join(body))


def e08() -> None:
    f = CANONICAL["E08"] / "metrics.csv"
    rows = read_csv(f)
    lab = {"gaussian": "Gaussian", "poisson": "Poisson", "binomial": "Binomial", "beta_obs": "Beta response"}
    cells = {}
    for r in rows:
        cells.setdefault((r["family"], r.get("param", ""), float(r["value"])), []).append(r)
    body = [r"\begin{tabular}{llcccc}\toprule",
            r" & & & \multicolumn{2}{c}{95\% interval coverage}\\\cmidrule(lr){4-5}",
            r"Family & Effect & log score gain per point & window without change & window with change & datasets\\\midrule"]

    def has_change(x):
        n, a, b = int(x["n"]), int(x["window_start"]), int(x["window_end"])
        return any(a <= int(n * j / 3) < b for j in (1, 2))

    def fl(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return float("nan")
    for (fam, par, val), sub in sorted(cells.items(), key=lambda kv: (["gaussian", "poisson", "binomial", "beta_obs"].index(kv[0][0]), kv[0][2])):
        reps = sorted({x["replicate"] for x in sub})
        g = np.array([np.nanmean([fl(x["logpd_diff"]) for x in sub if x["replicate"] == r]) for r in reps])
        with np.errstate(all="ignore"):
            c = np.array([np.nanmean([fl(x["coverage_95"]) for x in sub if x["replicate"] == r]) for r in reps])
        rng = np.random.default_rng(0)
        bs = [np.mean(g[rng.integers(0, len(g), len(g))]) for _ in range(2000)]
        c0 = np.array([fl(x["coverage_95"]) for x in sub if not has_change(x)])
        c1 = np.array([fl(x["coverage_95"]) for x in sub if has_change(x)])
        cov0 = f"{np.nanmean(c0):.3f}" if np.isfinite(c0).any() else "--"
        cov1 = f"{np.nanmean(c1):.3f}" if np.isfinite(c1).any() else "--"
        body.append(f"{lab[fam]} & {val:g} & {np.mean(g):.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}] & {cov0} & {cov1} & {len(g)}\\\\")
        tag = {"gaussian": "Gauss", "beta_obs": "Beta", "poisson": "Pois", "binomial": "Binom"}[fam] + ("Weak" if val in (0.5, 0.4, 1.5 if fam == "poisson" else -1, 0.35) else "Strong")
        if np.isfinite(c0).any():
            macro(f"Eeight{tag}CovNoChange", float(np.nanmean(c0)), rel(f) + f":{fam} {val:g} mean coverage_95, windows without a generating change", "{:.2f}")
            macro(f"Eeight{tag}CovChange", float(np.nanmean(c1)), rel(f) + f":{fam} {val:g} mean coverage_95, windows with a generating change", "{:.2f}")
        macro(f"Eeight{tag}Gain", float(np.mean(g)), rel(f) + f":{fam} {val:g} mean over datasets of window-mean logpd_diff", "{:.3f}")
    body += [r"\bottomrule\end{tabular}", ""]
    write("tab_E08_body", "\n".join(body))


def e10() -> None:
    d = latest("E10-V")
    f = d / "metrics.json"
    v = json.loads(f.read_text())["cells"]
    sv = rel(f)
    base = [c for c in v if not c.get("extended")]
    cv = next(c for c in base if c["n"] == 2048 and c["k_max"] == 20)
    macro("EtenVEndToEnd", cv["end_to_end_median_s"], sv + ":n2048 kmax20 end_to_end_median_s", "{:.2f}")
    macro("EtenVFwdBwd", cv["forward_backward_median_s"], sv + ":n2048 kmax20 forward_backward_median_s", "{:.2f}")
    macro("EtenVMem", cv["peak_memory_mb"], sv + ":n2048 kmax20 peak_memory_mb", "{:.0f}")
    macro("EtenVLoopFwdBwd", cv["forward_backward_loop_median_s"], sv + ":n2048 kmax20 forward_backward_loop_median_s", "{:.2f}")
    macro("EtenVSpeedup", cv["forward_backward_loop_median_s"] / cv["forward_backward_median_s"],
          sv + ":n2048 kmax20 loop / vectorised forward_backward median", "{:.1f}")
    c0 = next(c for c in base if c["n"] == min(c["n"] for c in base) and c["k_max"] == 20)
    macro("EtenVSpeedupSmall", c0["forward_backward_loop_median_s"] / c0["forward_backward_median_s"],
          sv + f":n{c0['n']} kmax20 loop / vectorised forward_backward median", "{:.0f}")
    macro("EtenVSmallN", c0["n"], sv + ": smallest n")
    macro("EtenVMemSmall", c0["peak_memory_mb"], sv + f":n{c0['n']} peak_memory_mb", "{:.1f}")
    macro("EtenVMaxDiff", max(c["loop_vs_vectorized_max_abs"] for c in base), sv + ": max loop_vs_vectorized_max_abs", "sci")
    k20 = sorted((c for c in base if c["k_max"] == 20), key=lambda c: c["n"])[-3:]
    xs = np.log([c["n"] for c in k20])
    macro("EtenVSlope", float(np.polyfit(xs, np.log([c["forward_backward_median_s"] for c in k20]), 1)[0]),
          sv + ": log-log slope of vectorised forward_backward over the three largest n, kmax 20", "{:.2f}")
    macro("EtenVLoopSlope", float(np.polyfit(xs, np.log([c["forward_backward_loop_median_s"] for c in k20]), 1)[0]),
          sv + ": log-log slope of loop forward_backward over the three largest n, kmax 20", "{:.2f}")
    env = json.loads((d / "manifest.json").read_text()).get("environment", {})
    macro("EtenVPython", ".".join(str(env.get("python", "")).split()[0].split(".")[:2]), rel(d / "manifest.json") + ": environment.python")
    body = [r"\begin{tabular}{rrrrrr}\toprule",
            r" & & \multicolumn{2}{c}{forward and backward (s)} & & \\\cmidrule(lr){3-4}",
            r"$n$ & $k_{\max}$ & loop & vectorised & end to end (s) & memory (MB)\\\midrule"]
    for c in sorted(v, key=lambda c: (c["n"], c["k_max"])):
        loop = f"{c['forward_backward_loop_median_s']:.4f}" if c.get("forward_backward_loop_median_s") is not None else "--"
        body.append(f"{c['n']} & {c['k_max']} & {loop} & {c['forward_backward_median_s']:.4f} & "
                    f"{c['end_to_end_median_s']:.4f} & {c['peak_memory_mb']:.1f}\\\\")
    for cv in (c for c in v if c.get("extended")):
        macro("EtenVBigEndToEnd", cv["end_to_end_median_s"], sv + f": n{cv['n']} end_to_end_median_s", "{:.2f}")
        macro("EtenVBigFwdBwd", cv["forward_backward_median_s"], sv + f": n{cv['n']} forward_backward_median_s", "{:.2f}")
        macro("EtenVBigMem", cv["peak_memory_mb"], sv + f": n{cv['n']} peak_memory_mb", "{:.0f}")
        macro("EtenVBigN", cv["n"], sv + ": extended n")
    body += [r"\bottomrule\end{tabular}", ""]
    write("tab_E10_body", "\n".join(body))


def sci(x: float, digits: int = 2) -> str:
    """LaTeX scientific notation, e.g. 1.07\times10^{-14}."""
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10 ** e
    return rf"{m:.{digits}f}\times10^{{{e}}}"


def e00() -> None:
    files = sorted(_paths.CONFIRMATORY.glob("E00_*/03a4d1c38bfe08c1/oracle_checks.json"))
    f = files[0]
    rows = json.loads(f.read_text())
    s = rel(f)
    groups = {
        "EzeroPartitionErr": ("forward_L_kn", "log_evidence", "conditional_evidence_pyk", "forward_L_nonuniform_hazard",
                              "forward_L_nonuniform_cohesion", "log_Ck_nonuniform_hazard", "log_Ck_nonuniform_cohesion",
                              "p_k_given_y"),
        "EzeroBoundaryErr": ("boundary_event_marginals", "ordered_boundary_posterior"),
        "EzeroCurveErr": ("bayes_curve_relative",),
        "EzeroSecondMomentErr": ("bayes_curve_second_moment_quad",),
        "EzeroQuadErr": ("analytic_vs_quadrature", "block_log_evidence"),
    }
    for name, qs in groups.items():
        v = max(r["max_error"] for r in rows if r["quantity"] in qs)
        macro(name, sci(v), s + ": max max_error over " + ", ".join(qs))
    macro("EzeroPassed", sum(bool(r["passed"]) for r in rows), s + ": count passed")
    macro("EzeroChecks", len(rows), s + ": rows")


def e02_macros() -> None:
    f = CANONICAL["E02"] / "metrics.csv"
    rows = read_csv(f)
    s = rel(f)
    fams = {}
    for r in rows:
        fams.setdefault(r["family"], []).append(r)
    strong = {k: max(v, key=lambda r: float(r["value"])) for k, v in fams.items()}
    weak = {k: min(v, key=lambda r: float(r["value"])) for k, v in fams.items()}
    for tag, sel in (("Strong", strong), ("Weak", weak)):
        lo = min(sel.values(), key=lambda r: float(r["mean_f1"]))
        hi = max(sel.values(), key=lambda r: float(r["mean_f1"]))
        # the text names these cells; stop if the extremes move
        assert lo["family"] == "gaussian" and hi["family"] == "beta_obs", (tag, lo["family"], hi["family"])
        macro(f"Etwo{tag}FOneMin", float(lo["mean_f1"]), s + f": min mean_f1 over {tag.lower()} cells ({lo['family']})", "{:.2f}")
        macro(f"Etwo{tag}FOneMax", float(hi["mean_f1"]), s + f": max mean_f1 over {tag.lower()} cells ({hi['family']})", "{:.2f}")


def e05_macros() -> None:
    f = CANONICAL["E05"] / "metrics.csv"
    rows = read_csv(f)
    s = rel(f)

    def cell(G, S, D):
        return next(r for r in rows if r["G"] == str(G) and r["S"] == str(S) and float(r["Delta"]) == D)
    for G, w in ((2, "Two"), (3, "Three")):
        c = cell(G, 48, 0.5)
        macro(f"Efive{w}DupWeak", float(c["mean_has_duplicate_templates"]), s + f": G{G} S48 D0.5 duplicate rate", "{:.2f}")
        macro(f"Efive{w}AccWeak", float(c["mean_accuracy"]), s + f": G{G} S48 D0.5 mean_accuracy", "{:.3f}")
    mid = [r for r in rows if float(r["Delta"]) == 1.5 and r["G"] != "1"]
    macro("EfiveAccMidMin", min(float(r["mean_accuracy"]) for r in mid), s + ": min accuracy at D1.5, G>1", "{:.3f}")
    strong = [r for r in rows if float(r["Delta"]) == 3.0 and r["G"] != "1"]
    macro("EfiveAccStrongMin", min(float(r["mean_accuracy"]) for r in strong), s + ": min accuracy at D3, G>1", "{:.2f}")
    macro("EfiveAccStrongMax", max(float(r["mean_accuracy"]) for r in strong), s + ": max accuracy at D3, G>1", "{:.2f}")
    macro("EfiveDupStrongMin", min(float(r["mean_has_duplicate_templates"]) for r in strong), s + ": min dup rate at D3", "{:.2f}")
    macro("EfiveDupStrongMax", max(float(r["mean_has_duplicate_templates"]) for r in strong), s + ": max dup rate at D3", "{:.2f}")
    reps = read_csv(CANONICAL["E05"] / "replicates.csv")
    macro("EfiveTraces", len(reps), rel(CANONICAL["E05"] / "replicates.csv") + ": rows")
    macro("EfiveMonotone", sum(r["monotone"] in ("True", "1", "true") for r in reps), rel(CANONICAL["E05"] / "replicates.csv") + ": monotone True")


def e07_macros() -> None:
    f = CANONICAL["E07"] / "metrics.csv"
    rows = read_csv(f)
    reps = read_csv(CANONICAL["E07"] / "replicates.csv")
    s = rel(f)

    def cell(data, fit, miss):
        return next(r for r in rows if r["data_family"] == data and r["fit_family"] == fit and r["missingness"] == miss)

    def bias(r):
        v = [float(x["k_map"]) - 3 for x in reps if x["cell_index"] == r["cell_index"] and x["fit_failed"] in ("False", "")]
        return float(np.mean(v))
    spec = {"Gauss": ("gaussian_reference", "gaussian"), "T": ("student_t3", "gaussian"),
            "Pois": ("overdispersed_poisson", "poisson"), "Nb": ("overdispersed_poisson", "negbin"),
            "Binom": ("beta_binomial", "binomial")}
    for tag, (data, fit) in spec.items():
        for mtag, miss in (("", "none"), ("Mthirty", "mcar_30"), ("Block", "single_block_15")):
            try:
                r = cell(data, fit, miss)
            except StopIteration:
                continue
            macro(f"Eseven{tag}{mtag}FOne", float(r["mean_f1"]), s + f": {data}/{fit}/{miss} mean_f1", "{:.3f}")
            macro(f"Eseven{tag}{mtag}Exact", float(r["mean_count_exact"]), s + f": {data}/{fit}/{miss} mean_count_exact", "{:.2f}")
            if mtag == "":
                macro(f"Eseven{tag}FOneLo", float(r["ci_lo_f1"]), s + f": {data}/{fit}/none ci_lo_f1", "{:.3f}")
                macro(f"Eseven{tag}FOneHi", float(r["ci_hi_f1"]), s + f": {data}/{fit}/none ci_hi_f1", "{:.3f}")
                macro(f"Eseven{tag}Bias", bias(r), rel(CANONICAL["E07"] / "replicates.csv") + f": {data}/{fit}/none mean k_map-3", "{:+.2f}")
    correct = [r for r in rows if r["is_correct"] == "True"]
    macro("EsevenCorrectBiasMax", max(abs(bias(r)) for r in correct), s + ": max |mean k_map-3| over correctly specified cells", "{:.2f}")
    macro("EsevenReplicates", len(reps), rel(CANONICAL["E07"] / "replicates.csv") + ": rows")
    macro("EsevenNonfinite", sum(r["log_normalizer_ok"] == "False" or r["fit_failed"] == "True" for r in reps),
          rel(CANONICAL["E07"] / "replicates.csv") + ": failed or non-finite rows")


def main() -> None:
    warnings.filterwarnings("ignore", message="Mean of empty slice")
    for fn in (ex1, e00, e01, e01_tables, e02, e02_macros, e03p, e04r, e05, e05_macros, e06r, e07, e07_macros, e08,
               e09, e09c, e08m, e10):
        fn()  # a missing artifact is an error, not a skipped table
    _paths.GENERATED.mkdir(parents=True, exist_ok=True)
    lines = ["% Generated by scripts/tables/build_tables.py from archived artifacts. Do not edit.",
             "% Each macro: value, then the artifact file and field it comes from."]
    for name, value, source in MACROS:
        lines.append(f"\\providecommand{{\\{name}}}{{{value}}}% {source}")
    (_paths.GENERATED / "results_macros.tex").write_text("\n".join(lines) + "\n")
    print(f"{len(MACROS)} macros")
    _paths.sync_shared()


if __name__ == "__main__":
    main()
