"""E04-R: replay of E04 (shared boundaries) with the metrics promised in the protocol.

Registered in ``.claude/skills/bayesbreak-release-audit/protocols/experiments.json``
(parent ``results/confirmatory/E04_shared_boundary/0d135a601bdf32b1``).

Cells, seeds, data generator, pooled and independent inference and the parent
aggregation are imported unchanged from ``scripts/run_e04_shared_boundary.py``
(existing columns must reproduce the parent). Added per-replicate metrics:

* ``pooled_own_f1``: pooled MAP boundaries scored against each sequence's own
  true boundaries, averaged over sequences;
* ``pooled_union_f1``: pooled MAP boundaries against the union of all true
  boundaries;
* ``oracle_f1``: known-group oracle (partial sharing): the shared and the
  non-shared sequences are pooled separately, each fit scored against its
  group's truth and averaged over sequences;
* ``pooled_k_map`` and the pooled ``p(k | y)``.

All F1 values use the parent's matching rule at tau = 3.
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
import run_e04_shared_boundary as e04  # noqa: E402

PARENT = HERE.parent / "results" / "confirmatory" / "E04_shared_boundary" / "0d135a601bdf32b1"


def _subset(dataset: dict, idx: list[int]) -> dict:
    d = dict(dataset)
    d["Y"] = dataset["Y"][:, idx]
    d["S"] = len(idx)
    d["boundaries_per_seq"] = [dataset["boundaries_per_seq"][i] for i in idx]
    return d


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _supplemental.add_cli(parser)
    args = parser.parse_args()
    C = e04.E04_CONFIG
    cfg = {"parent_config": C, "added_metrics": ["pooled_own_f1", "pooled_union_f1", "oracle_f1", "pooled_k_posterior"]}
    out, sha, cfg = _supplemental.prepare(args.supplemental or "E04-R", cfg, Path(__file__))
    log = open(out / "run_log.txt", "a")

    def say(msg):
        line = time.strftime("%H:%M:%S ") + msg
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    n, k_max, s2 = C["n"], C["k_max"], C["gaussian_sigma2"]
    nu, rho2 = C["gaussian_prior"]["nu"], C["gaussian_prior"]["rho2"]
    tau = C["boundary_tolerance_primary"]
    n_rep = 2 if args.quick else C["replicates"]
    cells, ci = [], 0
    for S in C["S_values"]:
        for nf in C["nonshared_fractions"]:
            cells.append({"cell_index": ci, "S": S, "nonshared_fraction": nf})
            ci += 1
    if args.quick:
        cells = cells[:2]
    summaries, rep_rows = [], []
    for cell in cells:
        t0 = time.time()
        rep_metrics, extra = [], []
        for rep in range(n_rep):
            ss = np.random.SeedSequence([*C["seed_base"], cell["cell_index"], rep])
            rng = np.random.default_rng(ss.spawn(2)[0])
            data = e04._generate_multi_sequence_dataset(
                n=n, S=cell["S"], nonshared_fraction=cell["nonshared_fraction"],
                true_boundaries=C["true_boundaries"], block_means=C["block_means"], sigma2=s2,
                nonshared_shift=C["nonshared_boundary_shift"], rng=rng,
            )
            pooled = e04._run_pooled_inference(data, k_max, s2, nu, rho2)
            indep = e04._run_independent_inference(data, k_max, s2, nu, rho2)
            m = e04._compute_replicate_metrics(data, pooled, indep)
            rep_metrics.append(m)
            pb = pooled["map_boundaries"][1:-1]
            own = [e04._compute_f1(pb, b[1:-1], tau)[2] for b in data["boundaries_per_seq"]]
            union = sorted({x for b in data["boundaries_per_seq"] for x in b[1:-1]})
            # Known-group oracle: pool each group separately.
            groups = [list(range(data["n_shared"])), list(range(data["n_shared"], data["S"]))]
            oracle = []
            for g in groups:
                if not g:
                    continue
                res = e04._run_pooled_inference(_subset(data, g), k_max, s2, nu, rho2)
                gb = res["map_boundaries"][1:-1]
                oracle += [e04._compute_f1(gb, data["boundaries_per_seq"][s][1:-1], tau)[2] for s in g]
            row = {
                "cell_index": cell["cell_index"], "S": cell["S"],
                "nonshared_fraction": cell["nonshared_fraction"], "replicate": rep,
                "pooled_f1_common": m["pooled_f1"], "pooled_own_f1": float(np.mean(own)),
                "pooled_union_f1": e04._compute_f1(pb, union, tau)[2],
                "indep_f1": m["indep_f1"], "oracle_f1": float(np.mean(oracle)),
                "pooled_k_map": int(pooled["k_map"]),
                "pooled_k_posterior": json.dumps([float(v) for v in pooled["k_posterior"]]),
            }
            extra.append(row)
            rep_rows.append(row)
        boot_rng = np.random.default_rng([20261021, 4, cell["cell_index"]])
        summary = e04._aggregate_cell(rep_metrics, cell, boot_rng, C["bootstrap_resamples"])
        for key in ("pooled_own_f1", "pooled_union_f1", "oracle_f1"):
            summary[f"mean_{key}"] = float(np.mean([r[key] for r in extra]))
        summaries.append(summary)
        say(f"cell {cell['cell_index']} S={cell['S']} nf={cell['nonshared_fraction']} "
            f"pooled(common)={summary['mean_pooled_f1']:.3f} own={summary['mean_pooled_own_f1']:.3f} "
            f"union={summary['mean_pooled_union_f1']:.3f} oracle={summary['mean_oracle_f1']:.3f} "
            f"indep={summary['mean_indep_f1']:.3f} {time.time() - t0:.1f}s")

    keys = sorted({k for s in summaries for k in s})
    with open(out / "metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for s in summaries:
            w.writerow({k: s.get(k, "") for k in keys})
    with open(out / "replicates.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rep_rows[0].keys()))
        w.writeheader()
        w.writerows(rep_rows)

    # The first-run artifact is not retained in the repository since release 2.2.0;
    # regenerate it with scripts/run_e04_shared_boundary.py to run the check.
    if not (PARENT / "metrics.csv").exists():
        _supplemental.finalize(out, reproduction="not run: first-run artifact absent")
        say("reproduction check skipped: first-run artifact absent")
        return
    with open(PARENT / "metrics.csv") as fh:
        parent = list(csv.DictReader(fh))
    worst, compared, bad = 0.0, 0, []
    for pr in parent:
        mine = [s for s in summaries if str(s["cell_index"]) == pr["cell_index"]]
        if not mine:
            continue
        for k, v in pr.items():
            try:
                a, b = float(v), float(mine[0][k])
            except (ValueError, KeyError, TypeError):
                continue
            if math.isnan(a) and math.isnan(b):
                continue
            rel = abs(a - b) / abs(a) if a != 0 else abs(b)
            compared += 1
            worst = max(worst, rel)
            if rel > 1e-12:
                bad.append((pr["cell_index"], k, a, b))
    report = {"compared_values": compared, "max_relative_difference": worst,
              "n_mismatches_over_1e-12": len(bad), "mismatches": bad[:50]}
    (out / "reproduction.json").write_text(json.dumps(report, indent=2) + "\n")
    _supplemental.finalize(out, reproduction=report)
    say(f"reproduction: {compared} values, max rel diff {worst:.3e}, mismatches {len(bad)}")


if __name__ == "__main__":
    main()
