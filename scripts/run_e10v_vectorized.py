"""E10-V: replay of the E10 scaling grid with the vectorized recursions.

Registered in ``.claude/skills/bayesbreak-release-audit/protocols/experiments.json``
(parent ``results/confirmatory/E10_scaling/bece422c9d90093f``). The data,
warm-up, repeats and thread settings are those of ``run_e10_scaling.py``,
whose cell benchmark is reused unchanged. In addition the retained loop
implementation (``dp.forward_backward(..., reference=True)``) is timed in the
same session and checked against the vectorized recursions.

Usage::

    python scripts/run_e10v_vectorized.py --supplemental E10-V
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import _supplemental  # noqa: E402
import run_e10_scaling as e10  # noqa: E402

PARENT = HERE.parent / "results" / "confirmatory" / "E10_scaling" / "bece422c9d90093f"


def _reference_timing(n: int, k_max: int, n_idx: int, k_idx: int, repeats: int) -> dict:
    from bayesbreak import BayesBreakGaussian
    from bayesbreak import dp

    X, y = e10._generate_data(n, n_idx, k_idx, rep_idx=0)
    est = BayesBreakGaussian(k_max=k_max, estimate_hyper=False, nu=0.0, rho2=4.0, sigma2=1.0,
                             prior_k=e10._geom_prior_log4).fit(X, y.ravel())
    lA = est.log_block_evidence_
    vec = dp.forward_backward(lA, n, k_max)
    times = []
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        ref = dp.forward_backward(lA, n, k_max, reference=True)
        times.append(time.perf_counter() - t0)
    diff = 0.0
    for a, b in zip(vec, ref):
        a, b = np.asarray(a), np.asarray(b)
        m = np.isfinite(a) | np.isfinite(b)
        if m.any():
            diff = max(diff, float(np.max(np.abs(a[m] - b[m]))))
    return {"forward_backward_loop_median_s": float(np.median(times)), "loop_vs_vectorized_max_abs": diff}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _supplemental.add_cli(parser)
    args = parser.parse_args()
    cfg = {"parent_config": e10.E10_CONFIG, "added": "loop reference timing in the same session",
           "extended_n": [4096], "extended_k_max": [20], "extended_warmup": 1, "extended_repeats": 3}
    out, sha, cfg = _supplemental.prepare(args.supplemental or "E10-V", cfg, Path(__file__))
    # The first-run artifact is optional (not retained since release 2.2.0); without it
    # the k_map agreement check is skipped and acceptance rests on loop/vectorised agreement.
    parent = ({(c["n"], c["k_max"]): c for c in json.loads((PARENT / "metrics.json").read_text())["cells"]}
              if (PARENT / "metrics.json").exists() else {})
    n_values = e10.E10_CONFIG["n_values"][:2] if args.quick else e10.E10_CONFIG["n_values"]
    k_values = e10.E10_CONFIG["k_max_values"]
    cells = []
    t_all = time.time()
    for ni, n in enumerate(n_values):
        for ki, k_max in enumerate(k_values):
            c = e10._benchmark_cell(n=n, k_max=k_max, n_idx=ni, k_max_idx=ki,
                                    warmup=e10.E10_CONFIG["warmup"], repeats=e10.E10_CONFIG["repeats"])
            c.update(_reference_timing(n, k_max, ni, ki, 3 if n >= 1024 else e10.E10_CONFIG["repeats"]))
            c["k_map_matches_parent"] = (c["k_map"] == parent[(n, k_max)]["k_map"]) if parent else None
            cells.append(c)
            print(f"n={n} k_max={k_max} fb={c['forward_backward_median_s']:.4f}s loop={c['forward_backward_loop_median_s']:.4f}s "
                  f"e2e={c['end_to_end_median_s']:.4f}s diff={c['loop_vs_vectorized_max_abs']:.1e}", flush=True)
    def write(cells_now):
        m = {"n_cells": len(cells_now), "n_failed": sum(c["failed"] for c in cells_now),
             "elapsed_seconds": time.time() - t_all, "cells": cells_now}
        (out / "metrics.json").write_text(json.dumps(m, indent=2) + "\n")
        ok_now = all(c["k_map_matches_parent"] is not False and c["loop_vs_vectorized_max_abs"] < 1e-10
                     for c in cells_now if not c.get("extended"))
        _supplemental.finalize(out, acceptance_passed=ok_now)
        return ok_now

    write(cells)  # the parent grid is saved before the larger sizes are attempted
    if not args.quick:
        # Larger n: vectorized recursions only (the loop reference is impractical here).
        for ni, n in enumerate(cfg["extended_n"], start=len(n_values)):
            for k_max in cfg["extended_k_max"]:
                c = e10._benchmark_cell(n=n, k_max=k_max, n_idx=ni, k_max_idx=k_values.index(k_max),
                                        warmup=cfg["extended_warmup"], repeats=cfg["extended_repeats"])
                c["extended"] = True
                cells.append(c)
                print(f"n={n} k_max={k_max} fb={c['forward_backward_median_s']:.3f}s e2e={c['end_to_end_median_s']:.3f}s "
                      f"mem={c['peak_memory_mb']:.0f}MB", flush=True)
    ok = write(cells)
    print("acceptance", ok)


if __name__ == "__main__":
    main()
