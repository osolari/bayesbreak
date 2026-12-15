"""E09-R: corrective real-data rerun with the real-data guard and full outputs.

Registered in ``.claude/skills/bayesbreak-release-audit/protocols/experiments.json``
(parent ``results/confirmatory/E09_real_data/0f5281c46ee8976e``).

* Data come only from SHA-256-verified raw files (``data/raw``); the parsed
  arrays are checked against the data hashes recorded by the parent run.
* Every parent cell is refitted with the parent's estimator settings and its
  log evidence and ``k_map`` are compared with the parent (reproduction check).
* A cell family (dataset, variant, count prior, minimum segment length) whose
  largest parent ``k_max`` is truncated (``k_map = k_max`` or
  ``P(k_max | y) >= 0.01``) is extended along ``k_max <- ceil(1.5 k_max)``
  until it is not truncated or ``k_max`` reaches ``floor(n / 4)``; a fit still
  truncated at that ceiling is reported as truncated.
* For the last fit of every family the full posterior summaries are stored in
  ``cells/<family>.npz``: MAP boundaries, ``p(k | y)``, boundary marginals
  conditional on ``k_map`` and mixed over ``k``, exact window-event
  probabilities (tau = 3, 10), the Bayes curve mean and standard deviation
  (mixed over ``k``) and hyperparameters.

Usage::

    PYTHONPATH=src python scripts/run_e09r_real_data.py --supplemental E09-R
"""

from __future__ import annotations

import argparse
import gc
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
import run_e09_real_data as parent_runner  # noqa: E402

PARENT = HERE.parent / "results" / "confirmatory" / "E09_real_data" / "0f5281c46ee8976e"  # optional

# Starting k_max ladder of every model family, as fitted by the first run
# (results/confirmatory/E09_real_data/0f5281c46ee8976e, not retained in the
# repository since release 2.2.0): (dataset, variant, prior, min_seg_len, k_max).
START_CELLS: list[tuple[str, str, str, int, int]] = [
    ('welllog', 'full', 'geometric_decay_log4', 1, 15),
    ('welllog', 'full', 'geometric_decay_log4', 1, 30),
    ('welllog', 'full', 'geometric_decay_log4', 1, 60),
    ('welllog', 'full_extended', 'geometric_decay_log4', 1, 100),
    ('welllog', 'full', 'uniform', 1, 15),
    ('welllog', 'full', 'uniform', 1, 30),
    ('welllog', 'full', 'uniform', 1, 60),
    ('welllog', 'full_extended', 'uniform', 1, 100),
    ('welllog', 'full_extended', 'geometric_decay_log4', 5, 100),
    ('welllog', 'full_extended', 'geometric_decay_log4', 10, 100),
    ('welllog', 'stride8', 'geometric_decay_log4', 1, 15),
    ('welllog', 'stride8', 'geometric_decay_log4', 1, 30),
    ('welllog', 'stride8', 'geometric_decay_log4', 1, 60),
    ('welllog', 'stride8', 'uniform', 1, 15),
    ('welllog', 'stride8', 'uniform', 1, 30),
    ('welllog', 'stride8', 'uniform', 1, 60),
    ('cgh', 'pooled', 'geometric_decay_log4', 1, 15),
    ('cgh', 'pooled', 'geometric_decay_log4', 1, 30),
    ('cgh', 'pooled', 'geometric_decay_log4', 1, 60),
    ('cgh', 'single_subject0', 'geometric_decay_log4', 1, 15),
    ('cgh', 'single_subject0', 'geometric_decay_log4', 1, 30),
    ('cgh', 'single_subject0', 'geometric_decay_log4', 1, 60),
    ('cgh', 'single_subject0', 'geometric_decay_log4', 1, 100),
    ('methylation', 'full', 'geometric_decay_log4', 1, 15),
    ('methylation', 'full', 'geometric_decay_log4', 1, 30),
    ('methylation', 'full', 'geometric_decay_log4', 1, 60),
    ('methylation', 'full_extended', 'geometric_decay_log4', 1, 120),
    ('methylation', 'full', 'uniform', 1, 15),
    ('methylation', 'full', 'uniform', 1, 30),
    ('methylation', 'full', 'uniform', 1, 60),
    ('methylation', 'full_extended', 'uniform', 1, 120),
]
# SHA-256 of the parsed arrays recorded by the first run; the data guard checks them.
DATA_SHA256: dict[str, str] = {
    'welllog': 'a3cbf113784463d0bdca4b9696c7aa239b66a9836a6fc104806fcf4e2631386f',
    'welllog_stride8': '85cf633323487550b78cdaa2160189aa22d90d2db5a97e83512c4b45250164e2',
    'cgh': '5de2d3ba07e341c89e810da566f2770b325399e6d40d24831bd57e7d0167af21',
    'methylation_y': '39337da5e43c5d014045e683da7f590a3d72d1b94623955eb8832118e60650e4',
    'methylation_phi': '0237720765d5ff3b7e2364f32def43f454cc41ca3acaff3e6aa2177c310c775c',
}


CONFIG: dict[str, Any] = {
    "parent_config": parent_runner.E09_CONFIG,
    "extension_factor": 1.5,
    "ceiling_fraction_of_n": 0.25,
    "truncation_rule": "k_map == k_max or P(k_max|y) >= 0.01",
    "window_tau": [3, 10],
    "bayes_curve": "mix_k",
    "data_guard": "verified raw files; parsed arrays must match DATA_SHA256",
}


def _summaries(est: Any, n: int) -> dict[str, np.ndarray]:
    from bayesbreak import dp

    if hasattr(est, "_dp_cache_"):
        c = est._dp_cache_
        L, R, lA0, log_g = c["log_left"], c["log_right"], c["log_block_evidence"], c["log_g"]
        A1 = getattr(est, "block_first_moment_", None)
    else:  # SharedBoundaryReplicatesSegmenter
        L, R, lA0, log_g = est.log_left_, est.log_right_, est.log_block_evidence_, est.log_g_table_
        A1 = est.block_posterior_mean_
    k_max = L.shape[0] - 1
    pk = np.asarray(est.k_posterior_, dtype=float)
    lpk = np.log(np.maximum(pk, 1e-300))
    seg = dp.segment_probabilities_mixed_k(L, R, lA0, n, k_max, pk, log_g_table=log_g)
    out = {
        "map_boundaries": np.asarray(est.map_boundaries_, dtype=int),
        "k_posterior": pk,
        "boundary_marginals_conditional": np.asarray(est.boundary_marginals_, dtype=float),
        "boundary_marginals_mixed": dp.boundary_event_marginals_marginalised(L, R, lpk, n, k_max),
        "window_events_tau3": dp.window_event_probabilities(seg, n, 3),
        "window_events_tau10": dp.window_event_probabilities(seg, n, 10),
    }
    A2 = getattr(est, "_block_second_moment_", None)
    if A1 is not None:
        m1 = dp.curve_from_segments(seg, A1, n)
        out["bayes_curve_mean"] = m1
        if A2 is not None:
            m2 = dp.curve_from_segments(seg, A2, n)
            out["bayes_curve_sd"] = np.sqrt(np.maximum(m2 - m1 * m1, 0.0))
    return out


def _fit(family: dict[str, Any], k_max: int, data: dict[str, Any]) -> tuple[Any, float]:
    from bayesbreak import BayesBreakBetaObs, BayesBreakGaussian, SharedBoundaryReplicatesSegmenter

    cfg = parent_runner.E09_CONFIG
    prior = parent_runner._get_prior(family["prior"])
    t0 = time.time()
    if family["dataset"] == "welllog":
        y, X, s2 = data["welllog"][family["variant_data"]]
        est = BayesBreakGaussian(
            k_max=k_max, estimate_hyper=True, sigma2=s2, prior_k=prior,
            length_prior=parent_runner._min_len_prior(family["min_seg_len"]),
        )
        est.fit(X, y)
    elif family["dataset"] == "cgh" and family["variant"] == "single_subject0":
        y, X, sw, s2 = data["cgh_single"]
        est = BayesBreakGaussian(
            k_max=k_max, estimate_hyper=False, nu=cfg["cgh_gaussian_prior_nu"],
            rho2=cfg["cgh_gaussian_prior_rho2"], sigma2=s2, prior_k=prior,
        )
        est.fit(X, y, sample_weight=sw)
    elif family["dataset"] == "cgh":
        Y, X, SW, s2 = data["cgh_pooled"]
        base = BayesBreakGaussian(
            k_max=k_max, estimate_hyper=False, nu=cfg["cgh_gaussian_prior_nu"],
            rho2=cfg["cgh_gaussian_prior_rho2"], sigma2=s2, prior_k=prior,
        )
        est = SharedBoundaryReplicatesSegmenter(base)
        est.fit(X, [Y[:, s] for s in range(Y.shape[1])],
                sample_weight=[SW[:, s] for s in range(Y.shape[1])])
    else:  # methylation, Beta response
        y, X, phi = data["methylation"]
        est = BayesBreakBetaObs(
            k_max=k_max, estimate_hyper=True, phi=phi,
            quadrature_points=cfg["beta_obs_quadrature_points"], prior_k=prior,
        )
        est.fit(X, y)
    return est, time.time() - t0


def _load_data() -> tuple[dict[str, Any], dict[str, Any]]:
    from bayesbreak.datasets import load_cgh, load_methylation, load_welllog

    h = parent_runner._sha256_array
    wl = load_welllog()
    cgh = load_cgh()
    meth = load_methylation()
    y8 = wl.y[::8]
    X8 = wl.X[::8]
    checks = {
        "welllog": h(wl.y) == DATA_SHA256["welllog"],
        "welllog_stride8": h(y8) == DATA_SHA256["welllog_stride8"],
        "cgh": h(cgh.y) == DATA_SHA256["cgh"],
        "methylation_y": h(meth.y) == DATA_SHA256["methylation_y"],
        "methylation_phi": h(meth.sample_weight) == DATA_SHA256["methylation_phi"],
    }
    if not all(checks.values()):
        raise SystemExit(f"data differ from the parent run: {checks}")
    Y = np.asarray(cgh.y)
    SW = np.asarray(cgh.sample_weight)
    s2_cgh = float(np.median([parent_runner._robust_sigma2(Y[:, s]) for s in range(Y.shape[1])]))
    data = {
        "welllog": {
            "full": (wl.y, wl.X, parent_runner._robust_sigma2(wl.y)),
            "stride8": (y8, X8, parent_runner._robust_sigma2(y8)),
        },
        "cgh_single": (Y[:, 0], cgh.X, SW[:, 0], s2_cgh),
        "cgh_pooled": (Y, cgh.X, SW, s2_cgh),
        "methylation": (meth.y, meth.X, meth.sample_weight),
    }
    provenance = {
        "welllog": {**{k: v for k, v in wl.metadata.items() if k != "path"}, "source": wl.source},
        "cgh": {**{k: v for k, v in cgh.metadata.items() if k != "path"}, "source": cgh.source},
        "methylation": {
            "raw_file": meth.metadata["raw_file"],
            "raw_sha256": meth.metadata["raw_sha256"],
            "url": meth.metadata["url"],
            "source": meth.source,
        },
        "data_hash_checks_against_parent": checks,
    }
    return data, provenance


def _families(parent_cells: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fams: dict[tuple, dict[str, Any]] = {}
    for c in parent_cells:
        variant = c["variant"]
        base_variant = "full" if variant in ("full", "full_extended") else variant
        key = (c["dataset"], base_variant, c["count_prior"], int(c["min_seg_len"]))
        fam = fams.setdefault(key, {
            "dataset": c["dataset"], "variant": base_variant, "prior": c["count_prior"],
            "min_seg_len": int(c["min_seg_len"]), "parent_cells": [],
            "variant_data": "stride8" if base_variant == "stride8" else "full",
        })
        fam["parent_cells"].append(c)
    return list(fams.values())


def _n_of(fam: dict[str, Any], data: dict[str, Any]) -> int:
    if fam["dataset"] == "welllog":
        return int(data["welllog"][fam["variant_data"]][0].shape[0])
    if fam["dataset"] == "cgh":
        return int(data["cgh_single"][0].shape[0])
    return int(data["methylation"][0].shape[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _supplemental.add_cli(parser)
    parser.add_argument("--only", default=None, help="comma-separated dataset names")
    args = parser.parse_args()
    exp_id = args.supplemental or "E09-R"
    out, sha, cfg = _supplemental.prepare(exp_id, CONFIG, Path(__file__))
    (out / "cells").mkdir(exist_ok=True)
    log = open(out / "run_log.txt", "a")

    def say(msg: str) -> None:
        line = time.strftime("%H:%M:%S ") + msg
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    data, provenance = _load_data()
    say(f"data verified against the recorded hashes: {provenance['data_hash_checks_against_parent']}")
    # The first-run artifact is optional: when present, every starting cell is also
    # checked against it (reproduction check); otherwise the frozen ladder is used.
    if (PARENT / "metrics.json").exists():
        parent_cells = json.loads((PARENT / "metrics.json").read_text())["cells"]
    else:
        parent_cells = [{"dataset": d, "variant": v, "count_prior": p, "min_seg_len": m, "k_max": k}
                        for d, v, p, m, k in START_CELLS]
    fams = _families(parent_cells)
    if args.only:
        keep = set(args.only.split(","))
        fams = [f for f in fams if f["dataset"] in keep]
    if args.quick:
        fams = fams[:1]

    rows: list[dict[str, Any]] = []
    families_out: list[dict[str, Any]] = []
    for fam in fams:
        n = _n_of(fam, data)
        ceiling = int(math.floor(cfg["ceiling_fraction_of_n"] * n))
        tag = f"{fam['dataset']}-{fam['variant']}-{fam['prior']}-m{fam['min_seg_len']}"
        ladder = sorted({int(c["k_max"]) for c in fam["parent_cells"]})
        if args.quick:
            ladder = ladder[:1]
        last_est = None
        last_row = None
        k_queue = list(ladder)
        while k_queue:
            k_max = k_queue.pop(0)
            last_est = est = None  # release the previous fit before the next one
            gc.collect()
            est, secs = _fit(fam, k_max, data)
            pk = np.asarray(est.k_posterior_)
            row = {
                "family": tag, "dataset": fam["dataset"], "variant": fam["variant"],
                "count_prior": fam["prior"], "min_seg_len": fam["min_seg_len"],
                "k_max": k_max, "k_map": int(est.k_map_), "p_k_kmax": float(pk[-1]),
                "truncated": bool(int(est.k_map_) == k_max or float(pk[-1]) >= 0.01),
                "log_evidence": float(est.log_evidence_), "elapsed_seconds": secs,
                "n": n, "ceiling": ceiling, "source": "parent_ladder" if k_max in ladder else "extension",
            }
            parents = [c for c in fam["parent_cells"] if int(c["k_max"]) == k_max and "log_evidence" in c]
            if parents:
                pc = parents[0]
                row["parent_log_evidence"] = float(pc["log_evidence"])
                row["parent_k_map"] = int(pc["k_map"])
                rel = abs(row["log_evidence"] - row["parent_log_evidence"]) / max(1.0, abs(row["parent_log_evidence"]))
                row["reproduction_rel_err"] = rel
                row["reproduces_parent"] = bool(rel <= 1e-12 and row["k_map"] == row["parent_k_map"])
            rows.append(row)
            say(f"{tag} k_max={k_max} k_map={row['k_map']} P(kmax)={row['p_k_kmax']:.3g} "
                f"logE={row['log_evidence']:.4f} {secs:.1f}s "
                + (f"repro={row.get('reproduces_parent')} rel={row.get('reproduction_rel_err', float('nan')):.2e}" if parents else "extension"))
            last_est, last_row = est, row
            if not k_queue and row["truncated"] and k_max < ceiling and not args.quick:
                k_queue.append(min(ceiling, int(math.ceil(cfg["extension_factor"] * k_max))))
        summ = _summaries(last_est, n)
        hyper = getattr(last_est, "hyper_", None)
        np.savez_compressed(out / "cells" / f"{tag}.npz", **summ)
        families_out.append({
            "family": tag, "final_k_max": last_row["k_max"], "k_map": last_row["k_map"],
            "p_k_kmax": last_row["p_k_kmax"], "truncated_at_ceiling": bool(last_row["truncated"]),
            "log_evidence": last_row["log_evidence"],
            "hyperparameters": {k: float(v) for k, v in (hyper or {}).items()},
            "npz": f"cells/{tag}.npz",
        })

    metrics = {
        "experiment_id": exp_id,
        "parent": str(PARENT.relative_to(HERE.parent)),
        "dataset_provenance": provenance,
        "rows": rows,
        "families": families_out,
        "n_parent_cells_reproduced": sum(1 for r in rows if r.get("reproduces_parent")),
        "n_parent_cells_checked": sum(1 for r in rows if "reproduces_parent" in r),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    _supplemental.finalize(out, n_rows=len(rows))
    say(f"done: {out}")


if __name__ == "__main__":
    main()
