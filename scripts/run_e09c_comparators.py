"""E09-C: change-point comparators on the real data (Python and R), scored against BayesBreak MAP.

Registered in ``.claude/skills/bayesbreak-release-audit/protocols/experiments.json``.
Run in the environment of ``environment.yml`` after ``scripts/setup_r_packages.sh``
(R 4.5 with DNAcopy and stepR, driven through rpy2)::

    python scripts/run_e09c_comparators.py --supplemental E09-C

* BayesBreak MAP boundaries are read from the E09-R artifact (final fit of the
  geometric-prior family of each dataset); the run fails if they are missing.
* ruptures (``model="l2"``) with ``jump=1`` (every index is a candidate) and
  ``min_size=2`` (the E09 BayesBreak fits allow length-1 segments; ruptures'
  l2 search is run at its smallest practical size), under a declared penalty
  grid: BIC ``2 sigma^2 log n`` and MBIC ``3 sigma^2 log n`` for PELT; Dynp
  (n <= 1200) and BinSeg with the number of change points matched to
  BayesBreak's MAP count.
* circular binary segmentation (``DNAcopy::segment``: alpha 0.01, 10000
  permutations, ``undo.splits = "none"``, seed 0) and SMUCE (``stepR::stepFit``:
  Gaussian family, alpha 0.05, noise level estimated by stepR), through the
  wrappers of :mod:`bayesbreak.baselines`. All comparators are unweighted.
* Every boundary set is stored; agreement is F1 at tau in {0, 3, 10} and the
  Hausdorff distance (in index units). Agreement is a diagnostic, not accuracy.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import _supplemental  # noqa: E402
import run_e09_real_data as e09  # noqa: E402

TAUS = (0, 3, 10)
FAMILIES = {
    "welllog_full": "welllog-full-geometric_decay_log4-m1",
    "welllog_stride8": "welllog-stride8-geometric_decay_log4-m1",
    "cgh_subject0": "cgh-single_subject0-geometric_decay_log4-m1",
}


def f1(a, b, tau):
    a, b = sorted(a), sorted(b)
    if not b:
        raise ValueError("reference boundary set is empty")
    if not a:
        return 0.0
    used, tp = set(), 0
    for x in a:
        c = [y for y in b if abs(y - x) <= tau and y not in used]
        if c:
            used.add(min(c, key=lambda y: abs(y - x)))
            tp += 1
    p, r = tp / len(a), tp / len(b)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def hausdorff(a, b):
    if not a or not b:
        return float("nan")
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = np.abs(a[:, None] - b[None, :])
    return float(max(d.min(axis=1).max(), d.min(axis=0).max()))


CBS = {"alpha": 0.01, "nperm": 10000, "undo_splits": "none", "seed": 0}
SMUCE = {"alpha": 0.05, "family": "gauss", "seed": 0}


def r_versions() -> dict:
    from importlib.metadata import version

    import rpy2.robjects as ro

    v = {"rpy2": version("rpy2"), "R": str(ro.r("R.version.string")[0])}
    for pkg in ("DNAcopy", "stepR"):
        v[pkg] = str(ro.r(f'as.character(packageVersion("{pkg}"))')[0])
    return v


def main() -> None:
    import ruptures as rpt
    from bayesbreak.baselines import segment_with
    from bayesbreak.datasets import load_cgh, load_welllog

    parser = argparse.ArgumentParser(description=__doc__)
    _supplemental.add_cli(parser)
    args = parser.parse_args()
    cfg = {"ruptures_version": rpt.__version__, "cost": "l2", "jump": 1, "min_size": 2,
           "pelt_penalties": {"BIC": "2 sigma2 log n", "MBIC": "3 sigma2 log n"},
           "count_matched": ["Dynp", "BinSeg"], "cbs": CBS, "smuce": SMUCE, "r": r_versions(),
           "taus": list(TAUS), "reference": "E09-R MAP"}
    out, sha, cfg = _supplemental.prepare(args.supplemental or "E09-C", cfg, Path(__file__))
    e09r = sorted((HERE.parent / "results" / "supplemental" / "E09-R").glob("*/cells"))
    if not e09r:
        raise SystemExit("E09-R artifact not found")
    cells = e09r[-1]
    wl = load_welllog()
    cgh = load_cgh()
    data = {
        "welllog_full": wl.y,
        "welllog_stride8": wl.y[::8],
        "cgh_subject0": np.asarray(cgh.y)[:, 0],
    }
    results = {}
    for name, y in data.items():
        npz = cells / f"{FAMILIES[name]}.npz"
        if not npz.exists():
            raise SystemExit(f"missing BayesBreak MAP for {name}: {npz}")
        bb = [int(b) for b in np.load(npz)["map_boundaries"][1:-1]]
        if not bb:
            raise SystemExit(f"BayesBreak MAP for {name} has no interior boundary")
        n = y.size
        s2 = e09._robust_sigma2(y)
        signal = y.reshape(-1, 1)
        sets = {}
        t0 = time.time()
        for lab, pen in (("PELT-BIC", 2 * s2 * math.log(n)), ("PELT-MBIC", 3 * s2 * math.log(n))):
            bk = rpt.Pelt(model="l2", min_size=2, jump=1).fit(signal).predict(pen=pen)
            sets[lab] = {"boundaries": [int(b) for b in bk[:-1]], "penalty": pen}
        k = len(bb)
        for lab, algo in (("Dynp-matched", rpt.Dynp(model="l2", min_size=2, jump=1)),
                          ("BinSeg-matched", rpt.Binseg(model="l2", min_size=2, jump=1))):
            if lab.startswith("Dynp") and n > 1200:
                sets[lab] = {"boundaries": None, "note": f"Dynp skipped for n={n} (quadratic memory)"}
                continue
            bk = algo.fit(signal).predict(n_bkps=k)
            sets[lab] = {"boundaries": [int(b) for b in bk[:-1]], "n_bkps": k}
        for lab, algo, kw in (("CBS", "cbs", CBS), ("SMUCE", "smuce", SMUCE)):
            t1 = time.time()
            try:
                res = segment_with(algo, y, **kw)
                sets[lab] = {"boundaries": [int(b) for b in res.boundaries], "package": res.package,
                             "package_version": res.package_version, "tuning": res.tuning,
                             "seconds": time.time() - t1}
            except Exception as exc:  # recorded, not hidden
                sets[lab] = {"boundaries": None, "note": f"{type(exc).__name__}: {exc}"}
        for lab, s in sets.items():
            if s["boundaries"] is None:
                continue
            s["n_boundaries"] = len(s["boundaries"])
            s.update({f"f1_tau{t}": f1(s["boundaries"], bb, t) for t in TAUS})
            s["hausdorff"] = hausdorff(s["boundaries"], bb)
        results[name] = {"n": n, "sigma2": s2, "bayesbreak_map": bb, "bayesbreak_k_map": k + 1,
                         "bayesbreak_source": str(npz.relative_to(HERE.parent)), "methods": sets,
                         "elapsed_seconds": time.time() - t0}
        print(name, {m: (v.get("n_boundaries"), round(v.get("f1_tau3", float("nan")), 3)) for m, v in sets.items()}, flush=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    _supplemental.finalize(out)


if __name__ == "__main__":
    main()
