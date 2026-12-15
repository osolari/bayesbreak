"""EX-1: archive the Gaussian worked example (results section, first figure and table).

Three segments of 50 observations with means (0, 1, -0.5), noise sd 0.25,
seed 0 (the values used by the earlier figure script), fitted with
BayesBreakGaussian(k_max=10, regression_curve="mix_k") and empirical-Bayes
hyperparameters; the count prior is the library default (geometric_0.5).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _supplemental  # noqa: E402

CONFIG = {"n_per_segment": [50, 50, 50], "means": [0.0, 1.0, -0.5], "sigma": 0.25, "seed": 0,
          "k_max": 10, "prior_k": "library default (geometric_0.5)", "hyperparameters": "empirical Bayes"}


def main() -> None:
    from bayesbreak import BayesBreakGaussian

    parser = argparse.ArgumentParser(description=__doc__)
    _supplemental.add_cli(parser)
    args = parser.parse_args()
    out, sha, cfg = _supplemental.prepare(args.supplemental or "EX-1", CONFIG, Path(__file__))
    rng = np.random.default_rng(CONFIG["seed"])
    mu = np.repeat(CONFIG["means"], CONFIG["n_per_segment"])
    y = mu + CONFIG["sigma"] * rng.standard_normal(mu.size)
    est = BayesBreakGaussian(k_max=CONFIG["k_max"], regression_curve="mix_k").fit(
        np.arange(y.size, dtype=float).reshape(-1, 1), y)
    k = np.arange(1, CONFIG["k_max"] + 1)
    payload = {
        "y": y.tolist(), "true_mean": mu.tolist(), "true_cuts": [50, 100],
        "hyperparameters": est.hyper_, "k_posterior": est.k_posterior_.tolist(), "k_map": int(est.k_map_),
        "posterior_mean_k": float(np.sum(k * est.k_posterior_)), "log_evidence": float(est.log_evidence_),
        "map_boundaries": [int(b) for b in est.map_boundaries_], "map_curve": est.map_curve_.tolist(),
        "bayes_curve_mean": est.bayes_curve_mean_.tolist(), "bayes_curve_sd": est.bayes_curve_sd_.tolist(),
        "boundary_marginals_conditional": est.boundary_marginals_.tolist(),
        "boundary_marginals_mixed": est.boundary_marginals_mixed_.tolist(),
        "window_events_tau2": est.window_event_probabilities(2).tolist(),
    }
    (out / "example.json").write_text(json.dumps(payload, indent=2) + "\n")
    _supplemental.finalize(out)
    print(out, payload["k_map"], payload["posterior_mean_k"], payload["log_evidence"])


if __name__ == "__main__":
    main()
