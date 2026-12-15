"""Check the parallel-EP block evidence in bayesbreak against dense quadrature.

Usage (repo root):  PYTHONPATH=src python docs/review/bayesbreak/step01/evidence/ep_site_normaliser_check.py

The repo EP (src/bayesbreak/families/logistic_normal/_ep.py, _pass_parallel)
sets the log site normaliser to
    log Zhat_i + 0.5*(log v_cav - log v_tilt)
which omits the mean terms 0.5*(m_cav^2/v_cav - m_tilt^2/v_tilt).
ep_fixed() below is the same scheme with the complete site normaliser.
"""
import math
import sys

import numpy as np

sys.path.insert(0, "src")
from bayesbreak.families.logistic_normal._ep import run_ep  # noqa: E402


def ref_log_evidence(y, nu, rho2):
    """log int N(t; nu, rho2) prod Bern(y_i | sigmoid t) dt on a dense grid."""
    s, n = y.sum(), y.size
    t = np.linspace(-30, 30, 200001)
    f = s * t - n * np.logaddexp(0, t) - (t - nu) ** 2 / (2 * rho2) - 0.5 * math.log(2 * math.pi * rho2)
    m = f.max()
    return m + math.log(np.trapezoid(np.exp(f - m), t))


def ep_fixed(y, nu, rho2, iters=200, damp=0.7, n_gh=60):
    n = y.size
    a = np.zeros(n); r = np.zeros(n); logc = np.zeros(n)
    gx, gw = np.polynomial.hermite.hermgauss(n_gh)
    lgw = np.log(gw) - 0.5 * math.log(math.pi)
    pp, pm = 1.0 / rho2, nu
    for _ in range(iters):
        P = pp + a.sum(); R = pm * pp + r.sum()
        cp = P - a; cr = R - r; vc = 1 / cp; mc = cr * vc
        th = mc[:, None] + np.sqrt(2 * vc)[:, None] * gx[None, :]
        lt = lgw[None, :] + y[:, None] * th - np.logaddexp(0, th)
        mx = lt.max(1, keepdims=True)
        lz = mx[:, 0] + np.log(np.exp(lt - mx).sum(1))
        wn = np.exp(lt - lz[:, None])
        mt = (wn * th).sum(1); vt = np.maximum((wn * th * th).sum(1) - mt * mt, 1e-12)
        a = damp * (1 / vt - cp) + (1 - damp) * a
        r = damp * (mt / vt - cr) + (1 - damp) * r
        logc = lz + 0.5 * (np.log(vc) - np.log(vt)) + 0.5 * (mc * mc / vc - mt * mt / vt)
    P = pp + a.sum(); R = pm * pp + r.sum(); v = 1 / P; m = R * v
    return logc.sum() + 0.5 * math.log(2 * math.pi * v) + 0.5 * m * m / v \
        - (0.5 * math.log(2 * math.pi * rho2) + 0.5 * pm * pm / rho2)


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    print(f"{'p':>5} {'B':>4} {'ref':>10} {'repo EP err':>12} {'fixed EP err':>13}")
    for p in (0.05, 0.5, 0.95):
        for B in (8, 32, 128):
            y = (rng.random(B) < p).astype(float)
            ref = ref_log_evidence(y, 0.0, 4.0)
            cur = run_ep(y, np.ones(B), 0.0, 4.0, None, None, None, max_iter=200,
                         tol_kl=1e-10, damping=0.7, n_gh=60)[0]
            print(f"{p:5.2f} {B:4d} {ref:10.4f} {cur - ref:12.4f} {ep_fixed(y, 0.0, 4.0) - ref:13.5f}")
