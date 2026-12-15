"""E09-X (extended real-data models) and E08-M (held-out prediction).

Both are registered, with their model sets and comparison rules, in
``.claude/skills/bayesbreak-release-audit/protocols/experiments.json`` before
any fit. Usage::

    PYTHONPATH=src python scripts/run_e09x_e08m.py --supplemental E09-X
    PYTHONPATH=src python scripts/run_e09x_e08m.py --supplemental E08-M   # after E09-X
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import _supplemental  # noqa: E402
import run_e09_real_data as e09  # noqa: E402

PRIOR = "geometric_0.25"
START_K = 60
TAUS = (0, 3, 10)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def load_all() -> dict[str, Any]:
    from bayesbreak.datasets import load_cgh, load_methylation, load_welllog

    wl = load_welllog()
    cgh = load_cgh()
    mb = load_methylation()
    mc = load_methylation(counts=True)
    Y = np.asarray(cgh.y)
    SW = np.asarray(cgh.sample_weight)
    s2 = float(np.median([e09._robust_sigma2(Y[:, s]) for s in range(Y.shape[1])]))
    return {
        "welllog": {"X": wl.X, "y": wl.y, "sigma2": e09._robust_sigma2(wl.y)},
        "cgh": {"X": cgh.X, "Y": Y, "SW": SW, "sigma2": s2},
        "methylation": {"X": mc.X, "counts": mc.y, "coverage": mc.metadata["coverage"],
                        "frac": mb.y, "phi": mb.sample_weight},
    }


# --------------------------------------------------------------------------
# Models (as registered)
# --------------------------------------------------------------------------

def make(model: str, k_max: int, D: dict[str, Any], *, phi: float | None = None, idx=None):
    """Return (estimator, X, y, fit_kwargs) for a registered model id.

    ``idx`` restricts the observations (training set for E08-M).
    """
    from bayesbreak import (
        BayesBreakBetaBinomialMean, BayesBreakBetaObs, BayesBreakBinomial,
        BayesBreakGaussian, BayesBreakGaussianNIG, PartitionPriorConfig,
    )

    sel = slice(None) if idx is None else idx
    if model.startswith("WL"):
        X, y = D["welllog"]["X"][sel], D["welllog"]["y"][sel]
        if model == "WL-G":
            est = BayesBreakGaussian(k_max=k_max, estimate_hyper=True, sigma2=D["welllog"]["sigma2"], prior_k=PRIOR)
        else:
            est = BayesBreakGaussianNIG(k_max=k_max, prior_k=PRIOR)
        return est, X, y, {}
    if model.startswith("CGH"):
        c = D["cgh"]
        X, y, w = c["X"][sel], c["Y"][sel, 0], c["SW"][sel, 0]
        if model == "CGH-NIG":
            return BayesBreakGaussianNIG(k_max=k_max, prior_k=PRIOR), X, y, {"sample_weight": w}
        infl = {"CGH-G1": 1.0, "CGH-G2": 2.0, "CGH-G4": 4.0}[model]
        est = BayesBreakGaussian(k_max=k_max, estimate_hyper=False, nu=0.0, rho2=4.0,
                                 sigma2=infl * c["sigma2"], prior_k=PRIOR)
        return est, X, y, {"sample_weight": w}
    m = D["methylation"]
    X = m["X"][sel]
    if model in ("METH-BIN", "METH-BIN-GAP"):
        pp = None
        if model == "METH-BIN-GAP":
            xx = m["X"][:, 0]
            pp = PartitionPriorConfig(boundary_hazard="poisson",
                                      parameters={"poisson_intensity": 1.0 / float(xx[-1] - xx[0])})
        est = BayesBreakBinomial(k_max=k_max, n_trials=m["coverage"][sel], estimate_hyper=False,
                                 alpha=1.0, beta=1.0, prior_k=PRIOR, partition_prior=pp)
        return est, X, m["counts"][sel], {}
    if model == "METH-BB":
        est = BayesBreakBetaBinomialMean(k_max=k_max, n_trials=m["coverage"][sel],
                                         phi=phi if phi is not None else "ml", prior_k=PRIOR)
        return est, X, m["counts"][sel], {}
    if model == "METH-BETA":
        est = BayesBreakBetaObs(k_max=k_max, estimate_hyper=True, phi=m["phi"][sel],
                                quadrature_points=e09.E09_CONFIG["beta_obs_quadrature_points"], prior_k=PRIOR)
        return est, X, m["frac"][sel], {}
    raise KeyError(model)


MODELS = {
    "welllog": ["WL-G", "WL-NIG"],
    "cgh": ["CGH-G1", "CGH-G2", "CGH-G4", "CGH-NIG"],
    "methylation": ["METH-BIN", "METH-BIN-GAP", "METH-BB", "METH-BETA"],
}


def _n(dataset: str, D) -> int:
    return {"welllog": D["welllog"]["y"].size, "cgh": D["cgh"]["Y"].shape[0],
            "methylation": D["methylation"]["counts"].size}[dataset]


def _summaries(est, n):
    from bayesbreak import dp

    c = est._dp_cache_
    seg = est.segment_probabilities(mixed=True)
    out = {
        "map_boundaries": np.asarray(est.map_boundaries_, dtype=int),
        "k_posterior": np.asarray(est.k_posterior_, dtype=float),
        "boundary_marginals_conditional": np.asarray(est.boundary_marginals_, dtype=float),
        "boundary_marginals_mixed": np.asarray(est.boundary_marginals_mixed_, dtype=float),
        "window_events_tau3": dp.window_event_probabilities(seg, n, 3),
        "window_events_tau10": dp.window_event_probabilities(seg, n, 10),
        "map_curve": np.asarray(est.map_curve_, dtype=float),
    }
    m1 = dp.curve_from_segments(seg, est.block_first_moment_, n)
    out["bayes_curve_mean"] = m1
    A2 = getattr(est, "_block_second_moment_", None)
    if A2 is not None:
        m2 = dp.curve_from_segments(seg, A2, n)
        out["bayes_curve_sd"] = np.sqrt(np.maximum(m2 - m1 * m1, 0.0))
    return out


def _f1(a, b, tau):
    a, b = list(a), list(b)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    used, tp = set(), 0
    for x in sorted(a):
        cands = [y for y in b if abs(y - x) <= tau and y not in used]
        if cands:
            used.add(min(cands, key=lambda y: abs(y - x)))
            tp += 1
    p, r = tp / len(a), tp / len(b)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


# --------------------------------------------------------------------------
# E09-X
# --------------------------------------------------------------------------

def run_e09x(out: Path, say, quick: bool) -> None:
    D = load_all()
    (out / "cells").mkdir(exist_ok=True)
    rows, finals = [], {}
    phi_profile = None
    for dataset, models in MODELS.items():
        n = _n(dataset, D)
        ceiling = n // 4
        for model in models:
            phi = None
            if model == "METH-BB":
                est, X, y, kw = make(model, 120 if not quick else 10, D)
                t0 = time.time()
                est.fit(X, y, **kw)
                phi, phi_profile = est.phi_, est.phi_profile_
                say(f"METH-BB phi profile {phi_profile} -> phi={phi} ({time.time() - t0:.1f}s)")
            k = START_K if not quick else 8
            while True:
                est, X, y, kw = make(model, k, D, phi=phi)
                t0 = time.time()
                est.fit(X, y, **kw)
                pk = np.asarray(est.k_posterior_)
                trunc = bool(int(est.k_map_) == k or pk[-1] >= 0.01)
                row = {"dataset": dataset, "model": model, "k_max": k, "k_map": int(est.k_map_),
                       "p_k_kmax": float(pk[-1]), "truncated": trunc, "log_evidence": float(est.log_evidence_),
                       "elapsed_seconds": time.time() - t0, "n": n, "ceiling": ceiling,
                       "hyperparameters": {a: float(b) for a, b in (est.hyper_ or {}).items()}}
                rows.append(row)
                say(f"{model} k_max={k} k_map={row['k_map']} P(kmax)={row['p_k_kmax']:.3g} "
                    f"logE={row['log_evidence']:.3f} {row['elapsed_seconds']:.1f}s")
                if not trunc or k >= ceiling or quick:
                    break
                k = min(ceiling, int(math.ceil(1.5 * k)))
            np.savez_compressed(out / "cells" / f"{model}.npz", **_summaries(est, n))
            finals[model] = dict(row, truncated_at_ceiling=bool(row["truncated"]), npz=f"cells/{model}.npz")
            if model == "METH-BB":
                finals[model]["phi"] = phi
                finals[model]["phi_profile"] = phi_profile

    # Pooled CGH vs union of per-subject MAPs (CGH-POOL from E09-R, CGH-UNION here).
    c = D["cgh"]
    S = c["Y"].shape[1] if not quick else 3
    k_subj = finals["CGH-G1"]["k_max"]
    from bayesbreak import BayesBreakGaussian, SharedBoundaryReplicatesSegmenter

    per_subject = []
    for s in range(S):
        est = BayesBreakGaussian(k_max=k_subj, estimate_hyper=False, nu=0.0, rho2=4.0,
                                 sigma2=c["sigma2"], prior_k=PRIOR)
        est.fit(c["X"], c["Y"][:, s], sample_weight=c["SW"][:, s])
        per_subject.append({"subject": s, "k_map": int(est.k_map_),
                            "p_k_kmax": float(est.k_posterior_[-1]),
                            "map_boundaries": [int(b) for b in est.map_boundaries_]})
    say(f"per-subject CGH fits done (S={S}, k_max={k_subj})")
    pooled_dir = sorted((HERE.parent / "results" / "supplemental" / "E09-R").glob("*/cells/cgh-pooled-*.npz"))
    pooled_b = None
    if pooled_dir:
        pooled_b = np.load(pooled_dir[-1])["map_boundaries"][1:-1].tolist()
    union = sorted({b for p in per_subject for b in p["map_boundaries"][1:-1]})
    agreement = None
    if pooled_b is not None:
        agreement = {
            f"tau{t}": [ _f1(p["map_boundaries"][1:-1], pooled_b, t) for p in per_subject] for t in TAUS
        }
    metrics = {"rows": rows, "final": finals,
               "cgh_pooled_vs_union": {"k_max_per_subject": k_subj, "per_subject": per_subject,
                                       "union_size": len(union), "union": union,
                                       "pooled_map_interior": pooled_b,
                                       "per_subject_f1_vs_pooled": agreement,
                                       "pooled_source": str(pooled_dir[-1].relative_to(HERE.parent)) if pooled_dir else None}}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


# --------------------------------------------------------------------------
# E08-M
# --------------------------------------------------------------------------

def _splits(D) -> dict[str, list[list[int]]]:
    spec = {"welllog": 40, "cgh": 20, "methylation": 20}
    out = {}
    for di, (ds, L) in enumerate(spec.items()):
        n = _n(ds, D)
        lo, hi = int(0.05 * n), int(0.95 * n) - L
        rng = np.random.default_rng([20261021, 8, di])
        starts: list[int] = []
        while len(starts) < 10:
            s = int(rng.integers(lo, hi))
            if all(abs(s - t) >= L + 1 for t in starts):
                starts.append(s)
        out[ds] = [list(range(s, s + L)) for s in sorted(starts)]
    return out


def run_e08m(out: Path, say, quick: bool) -> None:
    from bayesbreak.prediction import posterior_predictive_logpdf

    D = load_all()
    e09x = sorted((HERE.parent / "results" / "supplemental" / "E09-X").glob("*/metrics.json"))
    if not e09x:
        raise SystemExit("E08-M needs the E09-X final k_max values; run E09-X first")
    finals = json.loads(e09x[-1].read_text())["final"]
    splits = _splits(D)
    (out / "splits.json").write_text(json.dumps(splits) + "\n")
    rng_pit = np.random.default_rng([20261021, 8, 99])
    scores = []
    for ds, models in MODELS.items():
        n = _n(ds, D)
        for model in models:
            k = finals[model]["k_max"] if not quick else 8
            phi = finals[model].get("phi")
            for si, held in enumerate(splits[ds][: (2 if quick else 10)]):
                held = np.asarray(held)
                train = np.setdiff1d(np.arange(n), held)
                est, X, y, kw = make(model, k, D, phi=phi, idx=train)
                t0 = time.time()
                est.fit(X, y, **kw)
                est_full, Xh, yh, kwh = make(model, k, D, phi=phi, idx=held)
                if ds == "methylation" and model != "METH-BETA":
                    w_new = D["methylation"]["coverage"][held]
                elif "sample_weight" in kwh:
                    w_new = kwh["sample_weight"]
                else:
                    w_new = np.ones(held.size)
                per = posterior_predictive_logpdf(est, Xh, yh, sample_weight=w_new, per_sample=True,
                                                  extrapolation="error")
                row = {"dataset": ds, "model": model, "split": si, "k_max": k, "k_map_train": int(est.k_map_),
                       "n_heldout": int(held.size), "log_score": float(np.sum(per)),
                       "mean_log_score": float(np.mean(per)), "elapsed_seconds": time.time() - t0}
                if ds == "methylation" and model != "METH-BETA":
                    pits = []
                    for yy, ww, xx in zip(yh, w_new, Xh[:, 0]):
                        grid = np.arange(0, int(ww) + 1, dtype=float)
                        lp = posterior_predictive_logpdf(est, np.full((grid.size, 1), xx), grid,
                                                         sample_weight=np.full(grid.size, ww), per_sample=True)
                        pmf = np.exp(lp - np.logaddexp.reduce(lp))
                        cdf = np.cumsum(pmf)
                        lo_ = cdf[int(yy) - 1] if yy > 0 else 0.0
                        pits.append(float(lo_ + rng_pit.random() * pmf[int(yy)]))
                    row["pit"] = pits
                scores.append(row)
                say(f"{model} split {si} log score {row['log_score']:.3f} ({row['elapsed_seconds']:.1f}s)")
    (out / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
    paired = []
    for ds, models in MODELS.items():
        for a in models:
            for b in models:
                if a >= b:
                    continue
                sa = {r["split"]: r["log_score"] for r in scores if r["model"] == a}
                sb = {r["split"]: r["log_score"] for r in scores if r["model"] == b}
                d = np.array([sa[s] - sb[s] for s in sorted(sa) if s in sb])
                paired.append({"dataset": ds, "model_a": a, "model_b": b, "n_splits": int(d.size),
                               "mean_difference": float(d.mean()),
                               "se": float(d.std(ddof=1) / math.sqrt(d.size)) if d.size > 1 else float("nan"),
                               "n_splits_a_better": int((d > 0).sum())})
    (out / "paired_differences.json").write_text(json.dumps(paired, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _supplemental.add_cli(parser)
    args = parser.parse_args()
    exp = args.supplemental
    if exp not in ("E09-X", "E08-M"):
        raise SystemExit("--supplemental must be E09-X or E08-M")
    spec = _supplemental.registered(exp)
    cfg = {"registered": {k: v for k, v in spec.items() if k in ("models", "rules", "design")},
           "count_prior": PRIOR, "start_k_max": START_K}
    out, sha, cfg = _supplemental.prepare(exp, cfg, Path(__file__))
    log = open(out / "run_log.txt", "a")

    def say(msg):
        line = time.strftime("%H:%M:%S ") + msg
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    (run_e09x if exp == "E09-X" else run_e08m)(out, say, args.quick)
    _supplemental.finalize(out)
    say(f"done {out}")


if __name__ == "__main__":
    main()
