"""Show where the library's Poisson boundary hazard places a large design gap.

Usage (repo root):  PYTHONPATH=src python docs/review/bayesbreak/step01/evidence/poisson_hazard_interval_check.py

Design: x = 0..4, then a gap of 8, then 5 more points. The only large gap lies
between x[4] and x[5], i.e. at cut b = 5 (segments [0,5) and [5,10)).
Library mode "poisson" integrates intensity over (u_{b-1}, u_b] with midpoint
edges u; the event "at least one change between x[b-1] and x[b]" integrates
over (x[b-1], x[b]].
"""
import sys

import numpy as np

sys.path.insert(0, "src")
from bayesbreak.design_prior import build_log_prior_table  # noqa: E402
from bayesbreak.priors import PartitionPriorConfig  # noqa: E402

lam = 0.2
x = np.arange(10, dtype=float)
x[5:] += 7.0
u = np.concatenate(([x[0] - 0.5], 0.5 * (x[:-1] + x[1:]), [x[-1] + 0.5]))
cfg = PartitionPriorConfig(boundary_hazard="poisson", parameters={"poisson_intensity": lam})
table = build_log_prior_table(10, u, cfg)
print("cut  library log h   gap-based log(exp(lam*gap)-1)")
for b in range(1, 10):
    print(f"{b:3d}  {table[0, b]:12.4f}   {np.log(np.expm1(lam * (x[b] - x[b - 1]))):12.4f}")
