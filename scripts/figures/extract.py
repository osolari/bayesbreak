"""Stage A: extract figure data from archived artifacts into ``shared/figures/data``.

Reads only ``results/confirmatory`` and ``results/supplemental`` artifacts and
writes one ``<figure>.json`` per manuscript figure with a ``provenance`` block
(artifact directories, files and SHA-256). Stage B (``render.py``) reads only
these files. Nothing here fits a model.

Usage::

    python scripts/figures/extract.py --all
    python scripts/figures/extract.py --only fig_E01_recovery
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _paths  # noqa: E402

R = _paths.RESULTS
CONF = _paths.CONFIRMATORY
SUPP = _paths.SUPPLEMENTAL

# Confirmatory artifacts that the manuscripts report directly. Experiments whose
# first run was replayed or corrected are read from their supplement (``latest``).
CANONICAL = {
    "E00": CONF / "E00_exact" / "03a4d1c38bfe08c1",
    "E02": CONF / "E02_family_portability" / "621e2f1812b22ffa",
    "E05": CONF / "E05_latent_templates" / "d33f1c5e067d38ff",
    "E07": CONF / "E07_misspecification" / "a038ac8e7e4a17b9",
    "E08": CONF / "E08_posterior_prediction" / "a23d9fe92c02724c",
}


def latest(exp_id: str) -> Path | None:
    dirs = sorted((SUPP / exp_id).glob("*/manifest.json"))
    done = [d.parent for d in dirs if "utc_complete" in json.loads(d.read_text())]
    return done[-1] if done else None


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prov(*files: Path) -> dict:
    return {
        "artifacts": sorted({str(f.parent.relative_to(_paths.ROOT)) for f in files}),
        "files": {str(f.relative_to(_paths.ROOT)): sha(f) for f in files},
        "generator": "scripts/figures/extract.py",
    }


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def fl(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def wilson(k: float, n: float, z: float = 1.959964) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def reliability(p: np.ndarray, z: np.ndarray, n_bins: int = 12) -> list[dict]:
    """Reliability bins equally spaced in logit(p) over [1e-4, 1 - 1e-4]."""
    edges = 1 / (1 + np.exp(-np.linspace(-9.21, 9.21, n_bins + 1)))
    edges[0], edges[-1] = 0.0, 1.0
    out = []
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    for b in range(n_bins):
        m = idx == b
        cnt = int(m.sum())
        if cnt == 0:
            continue
        k = float(z[m].sum())
        lo, hi = wilson(k, cnt)
        out.append({"mean_pred": float(p[m].mean()), "freq": k / cnt, "lo": lo, "hi": hi, "count": cnt})
    return out


# ---------------------------------------------------------------------------
# Extractors
# ---------------------------------------------------------------------------

def fig_gaussian_example() -> dict:
    d = latest("EX-1")
    f = d / "example.json"
    return {"data": json.loads(f.read_text()), "provenance": prov(f)}


def fig_E01_recovery() -> dict:
    d = latest("E01-R")
    f = d / "metrics.csv"
    rows = []
    names = {"uniform": "geometric_0.5", "geometric_decay_log4": "geometric_0.25", "uniform_true": "uniform"}
    for r in read_csv(f):
        if r["k_true"] == "1":
            continue
        rows.append({
            "n": int(r["n"]), "k_true": int(r["k_true"]), "delta": fl(r["delta"]),
            "prior": names[r["prior"]],
            "f1": fl(r["mean_f1"]), "f1_lo": fl(r["f1_ci_lo"]), "f1_hi": fl(r["f1_ci_hi"]),
            "exact": fl(r["mean_count_exact"]), "exact_lo": fl(r["count_exact_ci_lo"]), "exact_hi": fl(r["count_exact_ci_hi"]),
            "mae": fl(r["mean_count_abs_error"]), "mae_lo": fl(r["count_abs_error_ci_lo"]), "mae_hi": fl(r["count_abs_error_ci_hi"]),
        })
    return {"rows": rows, "provenance": prov(f),
            "note": "prior label 'uniform' in the artifact is the library default geometric_0.5 (see E01-R)"}


def fig_E01_calibration() -> dict:
    d = latest("E01-R")
    files = sorted((d / "cells").glob("cell_*_geometric_decay_log4.npz"))
    pm, zm, pw, zw = [], [], [], []
    for f in files:
        a = np.load(f)
        truth = a["truth"]
        if not truth.any():
            continue  # k = 1 null cells carry no positives
        pm.append(a["bm_mixed"].ravel())
        zm.append(truth.ravel().astype(float))
        # window event at tau = 2: truth = a true boundary within +-2 cuts
        pw.append(a["window_tau2"].ravel())
        zw.append(_window_truth(truth, 2).ravel().astype(float))
    pm, zm, pw, zw = map(np.concatenate, (pm, zm, pw, zw))
    rm, rw = reliability(pm, zm), reliability(pw, zw)

    def ece(bins):
        tot = sum(b["count"] for b in bins)
        return float(sum(b["count"] * abs(b["mean_pred"] - b["freq"]) for b in bins) / tot)
    return {
        "marginal": rm, "window": rw, "ece_marginal": ece(rm), "ece_window": ece(rw),
        "brier_marginal": float(np.mean((pm - zm) ** 2)), "brier_window": float(np.mean((pw - zw) ** 2)),
        "n_cuts": int(pm.size), "n_positive": int(zm.sum()),
        "provenance": prov(*files),
    }


def _window_truth(truth: np.ndarray, tau: int) -> np.ndarray:
    out = np.zeros_like(truth, dtype=bool)
    m = truth.shape[1]
    for s in range(-tau, tau + 1):
        if s >= 0:
            out[:, : m - s] |= truth[:, s:]
        else:
            out[:, -s:] |= truth[:, : m + s]
    return out


def fig_E02_recovery() -> dict:
    f = CANONICAL["E02"] / "metrics.csv"
    rows = [{"family": r["family"], "param": r["param"], "value": fl(r["value"]),
             "f1": fl(r["mean_f1"]), "f1_lo": fl(r["f1_ci_lo"]), "f1_hi": fl(r["f1_ci_hi"]),
             "exact": fl(r["mean_count_exact"]), "exact_lo": fl(r["count_exact_ci_lo"]),
             "exact_hi": fl(r["count_exact_ci_hi"])} for r in read_csv(f)]
    return {"rows": rows, "provenance": prov(f)}


def fig_E03_irregular() -> dict:
    d = latest("E03-P")
    f1, f2 = d / "metrics.csv", d / "paired_differences.csv"
    return {"summary": read_csv(f1), "paired": read_csv(f2), "provenance": prov(f1, f2)}


def fig_E04_pooled() -> dict:
    d = latest("E04-R")
    f1, f2 = d / "metrics.csv", d / "replicates.csv"
    reps = read_csv(f2)
    rows = []
    for r in read_csv(f1):
        sub = [x for x in reps if x["cell_index"] == r["cell_index"]]
        def ci(key):
            v = np.array([fl(x[key]) for x in sub])
            se = v.std(ddof=1) / math.sqrt(v.size) if v.size > 1 else float("nan")
            return float(v.mean()), float(v.mean() - 1.96 * se), float(v.mean() + 1.96 * se)
        row = {"S": int(r["S"]), "f": fl(r["nonshared_fraction"])}
        for key in ("pooled_f1_common", "pooled_own_f1", "pooled_union_f1", "indep_f1", "oracle_f1"):
            row[key], row[key + "_lo"], row[key + "_hi"] = ci(key)
        row["pooled_k_map"] = float(np.mean([fl(x["pooled_k_map"]) for x in sub]))
        rows.append(row)
    return {"rows": rows, "provenance": prov(f1, f2)}


def fig_E05_templates() -> dict:
    f = CANONICAL["E05"] / "metrics.csv"
    rows = [{"G": int(r["G"]), "S": int(r["S"]), "Delta": fl(r["Delta"]),
             "acc": fl(r["mean_accuracy"]), "acc_lo": fl(r["accuracy_ci_lo"]), "acc_hi": fl(r["accuracy_ci_hi"]),
             "ari": fl(r["mean_ari"]), "ari_lo": fl(r["ari_ci_lo"]), "ari_hi": fl(r["ari_ci_hi"]),
             "dup": fl(r["mean_has_duplicate_templates"]), "dup_lo": fl(r["has_duplicate_templates_ci_lo"]),
             "dup_hi": fl(r["has_duplicate_templates_ci_hi"])} for r in read_csv(f)]
    return {"rows": rows, "provenance": prov(f)}


def fig_E06_nonconjugate() -> dict:
    d = latest("E06-R")
    f1, f2 = d / "metrics.csv", d / "fidelity.csv"
    blocks = read_csv(f1)
    cells = {}
    for r in blocks:
        key = (int(float(r["B"])), fl(r["p"]))
        cells.setdefault(key, []).append(r)
    rows = []
    for (B, p), sub in sorted(cells.items()):
        row = {"B": B, "p": p}
        for m in ("la", "jj", "ep"):
            v = np.array([fl(x[f"{m}_signed_err"]) for x in sub])
            row[m + "_median"] = float(np.median(v))
            row[m + "_q10"], row[m + "_q90"] = (float(np.percentile(v, 10)), float(np.percentile(v, 90)))
            row[m + "_absmax"] = float(np.max(np.abs(v)))
        rows.append(row)
    fid = read_csv(f2)
    fidelity = {}
    for m in ("laplace", "jj", "ep"):
        sub = [x for x in fid if x["method"] == m]
        fidelity[m] = {
            "tv": [fl(x["tv_pk"]) for x in sub],
            "sup_marginal": [fl(x["sup_marginal_diff"]) for x in sub],
            "map_equal_rate": float(np.mean([x["map_equal"] == "True" for x in sub])),
            "certificate": [fl(x["certificate_E_kref"]) for x in sub],
            "logodds_err": [fl(x["max_count_logodds_err"]) for x in sub],
            "certificate_holds_rate": float(np.mean([x["certificate_holds"] == "True" for x in sub])),
        }
    return {"blocks": rows, "fidelity": fidelity, "provenance": prov(f1, f2)}


def fig_E07_robustness() -> dict:
    f = CANONICAL["E07"] / "metrics.csv"
    rows = [{"data": r["data_family"], "fit": r["fit_family"], "correct": r["is_correct"] == "True",
             "miss": r["missingness"], "f1": fl(r["mean_f1"]), "f1_lo": fl(r["ci_lo_f1"]), "f1_hi": fl(r["ci_hi_f1"]),
             "exact": fl(r["mean_count_exact"]), "exact_lo": fl(r["ci_lo_count_exact"]),
             "exact_hi": fl(r["ci_hi_count_exact"])} for r in read_csv(f)]
    f2 = CANONICAL["E07"] / "replicates.csv"
    reps = read_csv(f2)
    bias = {}
    for r in reps:
        if r.get("fit_failed") == "True":
            continue
        key = (r["data_family"], r["fit_family"], r["missingness"])
        bias.setdefault(key, []).append(fl(r["k_map"]) - 3.0)
    brows = [{"data": k[0], "fit": k[1], "miss": k[2], "mean_kmap_minus_ktrue": float(np.nanmean(v)),
              "n": len(v)} for k, v in sorted(bias.items())]
    return {"rows": rows, "k_bias": brows, "provenance": prov(f, f2)}


def fig_E08_prediction() -> dict:
    f = CANONICAL["E08"] / "metrics.csv"
    reps = [r for r in read_csv(f) if r.get("failed") in ("False", "", None)]
    cells = {}
    for r in reps:
        cells.setdefault((r["family"], r["param"], fl(r["value"])), []).append(r)
    rows = []
    for (fam, par, val), sub in sorted(cells.items()):
        # average the held-out windows within each dataset, then summarise over datasets
        reps = sorted({x["replicate"] for x in sub})
        g = np.array([np.nanmean([fl(x["logpd_diff"]) for x in sub if x["replicate"] == r]) for r in reps])
        with np.errstate(all="ignore"):
            c = np.array([np.nanmean([fl(x["coverage_95"]) for x in sub if x["replicate"] == r]) for r in reps])
        g, c = g[np.isfinite(g)], c[np.isfinite(c)]
        if c.size < 2:
            c = np.array([np.nan, np.nan])

        def has_change(x):
            n, a, b = int(x["n"]), int(x["window_start"]), int(x["window_end"])
            return any(a <= int(n * j / 3) < b for j in (1, 2))

        split = {}
        for key, want in (("nochange", False), ("change", True)):
            with np.errstate(all="ignore"):
                cc = np.array([np.nanmean([fl(x["coverage_95"]) for x in sub if x["replicate"] == r and has_change(x) == want])
                               for r in reps])
            cc = cc[np.isfinite(cc)]
            if cc.size >= 2:
                h = 1.96 * cc.std(ddof=1) / math.sqrt(cc.size)
                split[key] = (float(cc.mean()), float(cc.mean() - h), float(cc.mean() + h))
            else:
                split[key] = (float("nan"),) * 3
        rows.append({"family": fam, "param": par, "value": val, "n": int(g.size),
                     "cov_nochange": split["nochange"], "cov_change": split["change"],
                     "gain": float(g.mean()), "gain_lo": float(g.mean() - 1.96 * g.std(ddof=1) / math.sqrt(g.size)),
                     "gain_hi": float(g.mean() + 1.96 * g.std(ddof=1) / math.sqrt(g.size)),
                     "coverage": float(c.mean()), "coverage_lo": float(c.mean() - 1.96 * c.std(ddof=1) / math.sqrt(c.size)),
                     "coverage_hi": float(c.mean() + 1.96 * c.std(ddof=1) / math.sqrt(c.size))})
    return {"rows": rows, "provenance": prov(f)}


def fig_E10_scaling() -> dict:
    d = latest("E10-V")
    f = d / "metrics.json"
    cells = json.loads(f.read_text())["cells"]
    rows = [{"n": c["n"], "k_max": c["k_max"], "t": c["end_to_end_median_s"], "mem": c["peak_memory_mb"],
             "fb_vec": c["forward_backward_median_s"], "fb_loop": c.get("forward_backward_loop_median_s"),
             "extended": bool(c.get("extended"))} for c in cells if not c.get("failed")]
    return {"rows": rows, "provenance": prov(f)}


def fig_decision_toy() -> dict:
    d = latest("TOY-S3")
    f = d / "toy.json"
    return {"data": json.loads(f.read_text()), "provenance": prov(f)}


def _npz(path: Path) -> dict:
    a = np.load(path)
    return {k: a[k].tolist() for k in a.files}


def _real(path_glob: str, exp: str) -> Path | None:
    d = latest(exp)
    if d is None:
        return None
    m = sorted(d.glob(path_glob))
    return m[-1] if m else None


def _raw_welllog() -> np.ndarray:
    return np.loadtxt(_paths.DATA_RAW / "well_log.txt")


def fig_welllog() -> dict:
    y = _raw_welllog()
    fg = _real("cells/WL-G.npz", "E09-X")
    fn = _real("cells/WL-NIG.npz", "E09-X")
    files = [_paths.DATA_RAW / "well_log.txt", fg, fn]
    return {"y": y.tolist(), "gauss": _npz(fg), "nig": _npz(fn), "provenance": prov(*files)}


def fig_cgh() -> dict:
    d = latest("E09-R")
    f_pool = sorted((d / "cells").glob("cgh-pooled-*.npz"))[-1]
    f_g = _real("cells/CGH-G1.npz", "E09-X")
    f_x = latest("E09-X") / "metrics.json"
    raw = _paths.DATA_RAW / "ACGH.RData"
    sys.path.insert(0, str(_paths.ROOT / "src"))
    from bayesbreak.datasets import load_cgh  # verifies the raw file's SHA-256 before parsing

    cgh = load_cgh()
    y0 = np.asarray(cgh.y)[:, 0]
    return {"y0": y0.tolist(), "pooled": _npz(f_pool), "subject0": _npz(f_g),
            "union": json.loads(f_x.read_text())["cgh_pooled_vs_union"],
            "raw_file": str(raw.relative_to(_paths.ROOT)),
            "provenance": prov(f_pool, f_g, f_x, raw)}


def fig_methylation() -> dict:
    raw = _paths.DATA_RAW / "test1.myCpG.txt"
    rows = [line.rstrip("\n").split("\t") for line in raw.read_text().splitlines()[1:]]
    rows.sort(key=lambda r: int(r[2]))
    pos = [int(r[2]) for r in rows]
    cov = [float(r[4]) for r in rows]
    frac = [float(r[5]) / 100 for r in rows]
    fb = _real("cells/METH-BIN.npz", "E09-X")
    fgap = _real("cells/METH-BIN-GAP.npz", "E09-X")
    fbb = _real("cells/METH-BB.npz", "E09-X")
    fbe = _real("cells/METH-BETA.npz", "E09-X")
    return {"position": pos, "coverage": cov, "fraction": frac,
            "binomial": _npz(fb), "binomial_gap": _npz(fgap), "betabinomial": _npz(fbb), "beta": _npz(fbe),
            "provenance": prov(raw, fb, fgap, fbb, fbe)}


def fig_heldout() -> dict:
    d = latest("E08-M")
    f1, f2 = d / "scores.json", d / "paired_differences.json"
    return {"scores": json.loads(f1.read_text()), "paired": json.loads(f2.read_text()), "provenance": prov(f1, f2)}


EXTRACTORS = {
    "fig_gaussian_example": fig_gaussian_example,
    "fig_E01_recovery": fig_E01_recovery,
    "fig_E01_calibration": fig_E01_calibration,
    "fig_E02_recovery": fig_E02_recovery,
    "fig_E03_irregular": fig_E03_irregular,
    "fig_E04_pooled": fig_E04_pooled,
    "fig_E05_templates": fig_E05_templates,
    "fig_E06_nonconjugate": fig_E06_nonconjugate,
    "fig_E07_robustness": fig_E07_robustness,
    "fig_E08_prediction": fig_E08_prediction,
    "fig_E10_scaling": fig_E10_scaling,
    "fig_decision_toy": fig_decision_toy,
    "fig_welllog": fig_welllog,
    "fig_cgh": fig_cgh,
    "fig_methylation": fig_methylation,
    "fig_heldout": fig_heldout,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", nargs="*", default=[])
    args = ap.parse_args()
    names = list(EXTRACTORS) if args.all else args.only
    _paths.FIG_DATA.mkdir(parents=True, exist_ok=True)
    for name in names:
        try:
            payload = EXTRACTORS[name]()
        except (TypeError, AttributeError, FileNotFoundError, IndexError, ValueError) as exc:
            print(f"skip {name}: artifact not available ({type(exc).__name__}: {exc})")
            continue
        (_paths.FIG_DATA / f"{name}.json").write_text(json.dumps(payload, separators=(",", ":")) + "\n")
        print(f"wrote {name}")


if __name__ == "__main__":
    main()
