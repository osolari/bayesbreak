"""E01-R: replay of E01 (Gaussian calibration) with per-position outputs.

Registered in ``.claude/skills/bayesbreak-release-audit/protocols/experiments.json``
(parent ``results/confirmatory/E01_gaussian_calibration/1e84a2673bc5b214``).

The E01 cells, seeds, data generator, inference and per-cell aggregation are
imported unchanged from ``scripts/run_e01_gaussian_calibration.py``. For each
replicate the run additionally stores, in ``cells/cell_XX.npz``:

* boundary probabilities mixed over ``k`` (the E01 calibration target) and
  conditional on ``k_map``;
* exact window-event probabilities ``P(a boundary within tau cuts | y)`` for
  ``tau in {2, 5}`` (mixed over ``k``);
* the true-boundary indicator for every cut.

The arm labelled ``uniform`` in E01 passed ``prior_k=None``, which resolves
to the library default ``geometric_0.5`` (``p(k) propto 2^{-(k-1)}``), not to a
uniform prior. The replay keeps it (to reproduce the parent) and labels it
``geometric_0.5``; it adds the same eight ablation cells with a genuinely
uniform ``p(k)`` (``prior = uniform_true``), on the same seeds.

Usage::

    PYTHONPATH=src python scripts/run_e01r_replay.py --supplemental E01-R
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import _supplemental  # noqa: E402
import run_e01_gaussian_calibration as e01  # noqa: E402

PARENT = HERE.parent / "results" / "confirmatory" / "E01_gaussian_calibration" / "1e84a2673bc5b214"


def _infer(y, x, n, prior_kind, k_max):
    """E01 inference plus conditional marginals and window events."""
    from bayesbreak import dp
    from bayesbreak.families.gaussian import BayesBreakGaussian

    if prior_kind == "uniform_true":
        est = BayesBreakGaussian(
            estimate_hyper=False, nu=float(e01.E01_CONFIG["gaussian_prior"]["mean"]),
            rho2=float(e01.E01_CONFIG["gaussian_prior"]["variance"]),
            sigma2=float(e01.E01_CONFIG["sigma"]) ** 2, k_max=k_max, prior_k="uniform",
        )
        est.fit(x.reshape(-1, 1), y)
        out = {
            "p_k_given_y": est.k_posterior_, "log_p_k_given_y": est.log_posterior_k_,
            "k_marg": int(est.k_map_), "p_k_marg": float(est.k_posterior_[est.k_map_ - 1]),
            "p_k_max": float(est.k_posterior_[k_max - 1]), "log_evidence": float(est.log_evidence_),
            "boundary_probs_marginal": dp.boundary_event_marginals_marginalised(
                est.log_left_, est.log_right_, est.log_posterior_k_, n, k_max),
            "map_boundaries": list(est.map_boundaries_),
            "bayes_curve": dp.bayes_regression_curve_mixed_k(
                est.log_left_, est.log_right_, est.log_block_evidence_,
                est.block_first_moment_, n, k_max, est.k_posterior_),
        }
    else:
        est = None
        out = e01.run_inference(y, x, n, prior_kind, k_max)
    return out, est


_LAST: dict = {}


def _capture_fits() -> None:
    """Keep a reference to the last fitted Gaussian estimator (no refit needed)."""
    from bayesbreak.families.gaussian import BayesBreakGaussian

    original = BayesBreakGaussian.fit

    def fit(self, *a, **k):
        res = original(self, *a, **k)
        _LAST["est"] = self
        return res

    BayesBreakGaussian.fit = fit


def _extras(n):
    from bayesbreak import dp

    est = _LAST["est"]
    seg = est.segment_probabilities(mixed=True)
    return {
        "bm_conditional": np.asarray(est.boundary_marginals_, dtype=float),
        "window_tau2": dp.window_event_probabilities(seg, n, 2),
        "window_tau5": dp.window_event_probabilities(seg, n, 5),
        "k_map": int(est.k_map_),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _supplemental.add_cli(parser)
    args = parser.parse_args()
    cfg = {
        "parent_config": e01.E01_CONFIG,
        "extra_outputs": ["bm_conditional", "window_tau2", "window_tau5", "truth"],
        "added_arm": "uniform_true on the eight ablation cells, same seeds",
        "relabel": {"uniform": "geometric_0.5 (prior_k=None resolved to the library default)"},
    }
    out, sha, cfg = _supplemental.prepare(args.supplemental or "E01-R", cfg, Path(__file__))
    (out / "cells").mkdir(exist_ok=True)
    log = open(out / "run_log.txt", "a")

    def say(msg):
        line = time.strftime("%H:%M:%S ") + msg
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    _capture_fits()
    k_max = e01.E01_CONFIG["k_max"]
    min_L = e01.E01_CONFIG["minimum_generating_segment_length"]
    taus = e01.E01_CONFIG["boundary_tolerances"]
    n_boot = e01.E01_CONFIG["bootstrap_resamples"]
    n_rep = 2 if args.quick else e01.E01_CONFIG["replicates"]
    cells = e01.enumerate_cells(include_ablation=True)
    extra_cells = [dict(c, prior="uniform_true") for c in cells if c["ablation"]]
    if args.quick:
        cells, extra_cells = cells[:2], extra_cells[:1]
    summaries = []
    for cell in cells + extra_cells:
        n, k_true, delta, ci = cell["n"], cell["k_true"], cell["delta"], cell["cell_index"]
        rep_metrics, store = [], {"bm_mixed": [], "bm_conditional": [], "window_tau2": [], "window_tau5": [], "truth": [], "k_map": []}
        t0 = time.time()
        for rep in range(n_rep):
            seed_seq = np.random.SeedSequence([20261021, 1, ci, rep])
            data = e01.generate_dataset(n, k_true, delta, 1.0, min_L, seed_seq)
            infer, _ = _infer(data["y"], data["x"], n, cell["prior"], k_max)
            rep_metrics.append(e01.compute_replicate_metrics(data, infer, taus))
            ex = _extras(n)
            truth = set(b for b in data["true_boundaries"] if b not in (0, n))
            store["bm_mixed"].append(np.asarray(infer["boundary_probs_marginal"], dtype=float))
            store["bm_conditional"].append(ex["bm_conditional"])
            store["window_tau2"].append(ex["window_tau2"])
            store["window_tau5"].append(ex["window_tau5"])
            store["truth"].append(np.array([i in truth for i in range(1, n)], dtype=bool))
            store["k_map"].append(ex["k_map"])
        boot_rng = np.random.default_rng([20261021, 2, ci])
        summary = e01.aggregate_cell(rep_metrics, cell, boot_rng, n_boot)
        summaries.append(summary)
        tag = f"cell_{ci:02d}_{cell['prior']}"
        np.savez_compressed(out / "cells" / f"{tag}.npz", **{k: np.asarray(v) for k, v in store.items()})
        say(f"{tag} n={n} k={k_true} delta={delta} {time.time() - t0:.1f}s")

    keys = sorted({k for s in summaries for k in s})
    with open(out / "metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for s in summaries:
            w.writerow({k: s.get(k, "") for k in keys})

    # Reproduction check against the parent (same prior labels as the parent). The
    # first-run artifact is not retained in the repository since release 2.2.0;
    # regenerate it with scripts/run_e01_gaussian_calibration.py to run the check.
    if not (PARENT / "metrics.csv").exists():
        _supplemental.finalize(out, reproduction="not run: first-run artifact absent")
        say("reproduction check skipped: first-run artifact absent")
        return
    with open(PARENT / "metrics.csv") as fh:
        parent_rows = list(csv.DictReader(fh))
    with open(out / "metrics.csv") as fh:
        rows = list(csv.DictReader(fh))
    worst, compared, mismatches = 0.0, 0, []
    for pr in parent_rows:
        match = [r for r in rows if all(r[k] == pr[k] for k in ("n", "k_true", "delta", "prior", "ablation"))]
        if not match:
            continue
        r = match[0]
        for k, v in pr.items():
            try:
                a, b = float(v), float(r[k])
            except (ValueError, KeyError):
                continue
            if math.isnan(a) and math.isnan(b):
                continue
            rel = abs(a - b) / max(1e-300, abs(a)) if a != 0 else abs(b)
            compared += 1
            worst = max(worst, rel)
            if rel > 1e-12:
                mismatches.append((pr["n"], pr["k_true"], pr["delta"], pr["prior"], k, a, b))
    report = {"compared_values": compared, "max_relative_difference": worst,
              "n_mismatches_over_1e-12": len(mismatches), "mismatches": mismatches[:50]}
    (out / "reproduction.json").write_text(json.dumps(report, indent=2) + "\n")
    _supplemental.finalize(out, reproduction=report)
    say(f"reproduction: {report['compared_values']} values, max rel diff {worst:.3e}, mismatches {len(mismatches)}")


if __name__ == "__main__":
    main()
