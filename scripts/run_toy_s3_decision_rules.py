"""TOY-S3: exact-enumeration toy for the decision-rule schematic.

Registered in ``.claude/skills/bayesbreak-release-audit/protocols/experiments.json``.

Gaussian, n = 24, true means (0, 1.2, 0.4) on [0, 8), [8, 16), [16, 24), sigma = 1,
prior N(0, 4) on segment means, p(k) propto 4^{-(k-1)} on k <= 5. Starting at
seed 0, the first seed is kept for which the three boundary summaries differ
pairwise as sets of cuts:

* coordinatewise modes: the k_map - 1 cuts with the largest boundary marginals
  (conditional on k_map);
* the joint MAP partition for k_map;
* the posterior-mean step locations: the k_map - 1 cuts with the largest
  absolute first differences of the Bayes curve (mixed over k).

The DP marginals, the count posterior and the Bayes curve are checked against
exhaustive enumeration of all partitions with k <= 5.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import _supplemental  # noqa: E402

CONFIG = {
    "n": 24, "means": [0.0, 1.2, 0.4], "cuts": [8, 16], "sigma": 1.0, "nu": 0.0, "rho2": 4.0,
    "k_max": 5, "prior_k": "geometric_0.25", "seed_scan": "first seed from 0", "max_seed": 5000,
}


def _analyse(seed: int):
    from bayesbreak import BayesBreakGaussian, dp

    n, k_max = CONFIG["n"], CONFIG["k_max"]
    rng = np.random.default_rng(seed)
    mu = np.repeat(CONFIG["means"], np.diff([0, *CONFIG["cuts"], n]))
    y = mu + CONFIG["sigma"] * rng.standard_normal(n)
    est = BayesBreakGaussian(
        k_max=k_max, estimate_hyper=False, nu=CONFIG["nu"], rho2=CONFIG["rho2"],
        sigma2=CONFIG["sigma"] ** 2, prior_k=CONFIG["prior_k"], regression_curve="mix_k",
    ).fit(np.arange(n, dtype=float).reshape(-1, 1), y)
    k = int(est.k_map_)
    if k < 2:
        return None
    coord = sorted((np.argsort(est.boundary_marginals_)[-(k - 1):] + 1).tolist())
    joint = [int(b) for b in est.map_boundaries_[1:-1]]
    curve = est.bayes_curve_mean_
    steps = sorted((np.argsort(np.abs(np.diff(curve)))[-(k - 1):] + 1).tolist())
    distinct = coord != joint and coord != steps and joint != steps
    return est, y, mu, coord, joint, steps, distinct


def _enumeration_check(est, n, k_max):
    from bayesbreak import dp

    lA0 = est.log_block_evidence_
    log_C = dp.compute_log_C_k(None, n, k_max)
    log_pk = est._build_log_p_k(k_max)
    parts, lw = [], []
    for k in range(1, k_max + 1):
        for c in itertools.combinations(range(1, n), k - 1):
            b = (0, *c, n)
            parts.append(b)
            lw.append(sum(lA0[i, j] for i, j in zip(b[:-1], b[1:])) - log_C[k] + log_pk[k])
    lw = np.array(lw)
    w = np.exp(lw - np.logaddexp.reduce(lw))
    pk = np.zeros(k_max)
    curve = np.zeros(n)
    for b, wt in zip(parts, w):
        pk[len(b) - 2] += wt
        for i, j in zip(b[:-1], b[1:]):
            curve[i:j] += wt * est.block_first_moment_[i, j]
    return {
        "max_abs_diff_p_k": float(np.max(np.abs(pk - est.k_posterior_))),
        "max_abs_diff_bayes_curve": float(np.max(np.abs(curve - est.bayes_curve_mean_))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _supplemental.add_cli(parser)
    args = parser.parse_args()
    out, sha, cfg = _supplemental.prepare(args.supplemental or "TOY-S3", CONFIG, Path(__file__))
    for seed in range(CONFIG["max_seed"]):
        res = _analyse(seed)
        if res is not None and res[-1]:
            break
    else:
        raise SystemExit("no seed satisfies the criterion")
    est, y, mu, coord, joint, steps, _ = res
    check = _enumeration_check(est, CONFIG["n"], CONFIG["k_max"])
    payload = {
        "seed": seed, "y": y.tolist(), "true_mean": mu.tolist(), "true_cuts": CONFIG["cuts"],
        "k_map": int(est.k_map_), "k_posterior": est.k_posterior_.tolist(),
        "boundary_marginals_conditional": est.boundary_marginals_.tolist(),
        "boundary_marginals_mixed": est.boundary_marginals_mixed_.tolist(),
        "bayes_curve_mean": est.bayes_curve_mean_.tolist(),
        "bayes_curve_sd": est.bayes_curve_sd_.tolist(),
        "map_curve": est.map_curve_.tolist(),
        "coordinatewise_modes": coord, "joint_map": joint, "posterior_mean_steps": steps,
        "enumeration_check": check,
    }
    (out / "toy.json").write_text(json.dumps(payload, indent=2) + "\n")
    _supplemental.finalize(out, seed=seed, enumeration_check=check)
    print(f"seed={seed} k_map={est.k_map_} coord={coord} joint={joint} steps={steps} check={check}")


if __name__ == "__main__":
    main()
