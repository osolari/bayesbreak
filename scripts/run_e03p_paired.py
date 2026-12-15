"""E03-P: irregular-design prior comparison with common random numbers.

Registered in ``.claude/skills/bayesbreak-release-audit/protocols/experiments.json``
(parent ``results/confirmatory/E03_irregular_design/e0d11782dcbd95ff``).

E03 seeded each (gap, template, prior) cell separately, so the four priors
were compared on different simulated datasets. E03-P draws one dataset per
(gap G, template, replicate) with seed ``[20261021, 3, 100 + data_cell, rep]``
and analyses it under every prior:

* A ``uniform``, B ``gap_hazard`` (explicit hazard = gap width),
  C ``length_cohesion``, D ``combined`` (as E03);
* E ``poisson_gap``: homogeneous Poisson change process on the observation
  axis, boundary odds ``exp(lambda (x_b - x_{b-1})) - 1``, with
  ``lambda = (k* - 1) / (x_n - x_1)`` fixed before the run so that the prior
  expected number of changes over the design equals ``k* - 1 = 2``.

Per replicate it stores the E03 metrics, the posterior probability of a
boundary exactly at the gap cut and the exact window mass within +-3 cuts of
the gap and of each true boundary. Paired differences against prior A are
summarised with percentile bootstrap intervals over replicates.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import _supplemental  # noqa: E402
import run_e03_irregular_design as e03  # noqa: E402

PRIORS = ["uniform", "gap_hazard", "length_cohesion", "combined", "poisson_gap"]


def _prior(name, x, u):
    from bayesbreak.priors import PartitionPriorConfig

    if name != "poisson_gap":
        return e03._build_prior_config(name, x, u)
    lam = (e03.E03_CONFIG["k_true"] - 1) / float(x[-1] - x[0])
    return PartitionPriorConfig(boundary_hazard="poisson", parameters={"poisson_intensity": lam})


def _fit(data, cfg_prior):
    from bayesbreak.families.gaussian import BayesBreakGaussian

    C = e03.E03_CONFIG
    est = BayesBreakGaussian(
        k_max=C["k_max"], estimate_hyper=False, nu=C["gaussian_prior"]["nu"],
        rho2=C["gaussian_prior"]["rho2"], sigma2=C["gaussian_sigma2"],
        partition_prior=cfg_prior, boundary_coordinates=data["u"], prior_k="geometric_0.25",
    )
    est.fit(data["x"].reshape(-1, 1), data["y"])
    return est


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _supplemental.add_cli(parser)
    args = parser.parse_args()
    C = e03.E03_CONFIG
    cfg = {"parent_config": C, "priors": PRIORS, "seed": "[20261021, 3, 100 + data_cell, rep]",
           "poisson_gap_intensity": "(k_true - 1) / (x_n - x_1)", "window_tau": 3,
           "count_prior": "geometric_0.25"}
    out, sha, cfg = _supplemental.prepare(args.supplemental or "E03-P", cfg, Path(__file__))
    log = open(out / "run_log.txt", "a")

    def say(msg):
        line = time.strftime("%H:%M:%S ") + msg
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    n, gs = C["n"], C["gap_start_idx"]
    n_rep = 2 if args.quick else C["replicates"]
    gap_cut = C["gap_index_boundary"]
    rows = []
    data_cell = 0
    for G in C["grid_gaps"]:
        x = e03._build_observation_coords(n, G, gs)
        u = e03._build_boundary_coords(x)
        priors = {p: _prior(p, x, u) for p in PRIORS}
        for template in C["true_templates"]:
            t0 = time.time()
            for rep in range(n_rep):
                ss = np.random.SeedSequence([*C["seed_base"], 100 + data_cell, rep])
                rng = np.random.default_rng(ss.spawn(2)[0])
                data = e03._generate_dataset(n=n, gap=G, gap_start_idx=gs, true_template=template,
                                             block_means=C["block_means"], sigma2=C["gaussian_sigma2"], rng=rng)
                for pname, pcfg in priors.items():
                    est = _fit(data, pcfg)
                    from bayesbreak.dp import boundary_event_marginals_marginalised

                    bm = boundary_event_marginals_marginalised(
                        est.log_left_, est.log_right_, est.log_posterior_k_, n, C["k_max"])
                    infer = {"bm_margk": bm, "p_b_gap": float(bm[gap_cut - 1]), "k_map": est.k_map_,
                             "map_boundaries": est.map_boundaries_, "k_posterior": est.k_posterior_,
                             "log_evidence": est.log_evidence_, "map_curve": est.map_curve_}
                    m = e03._compute_replicate_metrics(data, infer, pname)
                    win = est.window_event_probabilities(3, mixed=True)
                    m.update({
                        "data_cell": data_cell, "replicate": rep,
                        "window_gap_pm3": float(win[gap_cut - 1]),
                        "window_true_pm3_mean": float(np.mean([win[b - 1] for b in template])),
                        "false_at_gap": int(gap_cut in est.map_boundaries_[1:-1] and gap_cut not in template),
                        "log_evidence": float(est.log_evidence_),
                    })
                    rows.append(m)
            say(f"G={G} template={template} {time.time() - t0:.1f}s")
            data_cell += 1

    keys = list(rows[0].keys())
    with open(out / "replicates.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    # Paired differences against prior A (uniform), percentile bootstrap.
    rng = np.random.default_rng([20261021, 3, 999])
    metrics = ["f1", "p_b_gap", "window_gap_pm3", "window_true_pm3_mean", "count_exact", "false_at_gap", "brier"]
    summary, paired = [], []
    for dc in sorted({r["data_cell"] for r in rows}):
        sub = [r for r in rows if r["data_cell"] == dc]
        base = {r["replicate"]: r for r in sub if r["prior"] == "uniform"}
        for p in PRIORS:
            mine = {r["replicate"]: r for r in sub if r["prior"] == p}
            reps = sorted(mine)
            s = {"data_cell": dc, "gap": sub[0]["gap"], "true_template": sub[0]["true_template"], "prior": p,
                 "n_replicates": len(reps)}
            for mname in metrics:
                v = np.array([float(mine[r][mname]) for r in reps])
                s[f"mean_{mname}"] = float(np.nanmean(v))
                if p != "uniform":
                    d = v - np.array([float(base[r][mname]) for r in reps])
                    boots = [np.nanmean(d[rng.integers(0, d.size, d.size)]) for _ in range(2000)]
                    paired.append({"data_cell": dc, "gap": s["gap"], "true_template": s["true_template"],
                                   "prior": p, "metric": mname, "mean_difference_vs_uniform": float(np.nanmean(d)),
                                   "ci_lo": float(np.percentile(boots, 2.5)), "ci_hi": float(np.percentile(boots, 97.5))})
            summary.append(s)
    for name, data in (("metrics.csv", summary), ("paired_differences.csv", paired)):
        with open(out / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
    _supplemental.finalize(out, n_rows=len(rows))
    say(f"done {out}")


if __name__ == "__main__":
    main()
