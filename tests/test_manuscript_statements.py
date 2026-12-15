"""Numerical checks of statements added in release 2.2.0 (manuscript T1, T2, T3).

T1  Proposition prop:score-mixture: the template criterion equals a reweighted
    mixture log likelihood plus S log Z, and the bounds (b), (c).
T2  The expected log-score gap in the shared-boundary consistency theorem is a
    Kullback--Leibler divergence between integrated laws (Gaussian blocks).
T3  Corollary cor:one-sided-errors: one-sided block errors move log L_{k,n} by
    at most k eps downward, count log odds by max(k, k') eps and ordered
    boundary log odds by k eps.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from bayesbreak import BayesBreakGaussian, dp

# ---------------------------------------------------------------------------
# T1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(20))
def test_score_criterion_is_reweighted_mixture(seed: int) -> None:
    rng = np.random.default_rng(seed)
    G, S = rng.integers(2, 5), rng.integers(1, 30)
    w = rng.uniform(1e-4, 1.0, G)                     # template prior probabilities
    logM = rng.normal(-20.0, 5.0, (S, G))             # log integrated likelihoods
    pi = rng.dirichlet(np.ones(G))
    F = np.sum(logsumexp(np.log(pi) + np.log(w) + logM, axis=1))
    Z = np.sum(pi * w)
    pi_p = pi * w / Z
    l_mix = np.sum(logsumexp(np.log(pi_p) + logM, axis=1))
    # (a)
    assert F == pytest.approx(l_mix + S * np.log(Z), rel=1e-12, abs=1e-9)
    # (b)
    assert 1.0 / np.sum(pi_p / w) == pytest.approx(Z, rel=1e-12)
    # (c)
    upper = l_mix + S * np.sum(pi_p * np.log(w))
    assert F <= upper + 1e-9
    assert upper <= l_mix + 1e-9


# ---------------------------------------------------------------------------
# T2
# ---------------------------------------------------------------------------


def _integrated_cov(n: int, t: tuple[int, ...], sigma2: float, rho2: float) -> np.ndarray:
    C = sigma2 * np.eye(n)
    for a, b in zip(t[:-1], t[1:]):
        C[a:b, a:b] += rho2
    return C


def _log_M(y: np.ndarray, t: tuple[int, ...], est: BayesBreakGaussian, hyper: dict) -> float:
    lA, _ = est._compute_block_evidence(y, hyper, np.ones(y.size))
    return float(sum(lA[a, b] for a, b in zip(t[:-1], t[1:])))


def test_block_evidence_is_integrated_gaussian_law() -> None:
    rng = np.random.default_rng(3)
    n, sigma2, rho2 = 7, 1.3, 2.1
    est = BayesBreakGaussian(estimate_hyper=False, nu=0.0, rho2=rho2, sigma2=sigma2)
    est.likelihood_power_ = np.ones(n)
    hyper = {"nu": 0.0, "rho2": rho2, "sigma2": sigma2}
    for t in [(0, 7), (0, 3, 7), (0, 2, 5, 7)]:
        y = rng.normal(size=n)
        ref = multivariate_normal(np.zeros(n), _integrated_cov(n, t, sigma2, rho2)).logpdf(y)
        assert _log_M(y, t, est, hyper) == pytest.approx(ref, abs=1e-10)


def test_expected_score_gap_is_kl() -> None:
    rng = np.random.default_rng(11)
    n, sigma2, rho2 = 6, 1.0, 4.0
    t_star, t_alt = (0, 3, 6), (0, 2, 6)
    C_star, C_alt = _integrated_cov(n, t_star, sigma2, rho2), _integrated_cov(n, t_alt, sigma2, rho2)
    inv = np.linalg.inv(C_alt)
    kl = 0.5 * (np.trace(inv @ C_star) - n + np.linalg.slogdet(C_alt)[1] - np.linalg.slogdet(C_star)[1])
    est = BayesBreakGaussian(estimate_hyper=False, nu=0.0, rho2=rho2, sigma2=sigma2)
    est.likelihood_power_ = np.ones(n)
    hyper = {"nu": 0.0, "rho2": rho2, "sigma2": sigma2}
    Y = rng.multivariate_normal(np.zeros(n), C_star, size=4000)
    D = np.array([_log_M(y, t_star, est, hyper) - _log_M(y, t_alt, est, hyper) for y in Y])
    se = D.std(ddof=1) / np.sqrt(D.size)
    assert kl > 0
    assert abs(D.mean() - kl) < 4.0 * se


# ---------------------------------------------------------------------------
# T3
# ---------------------------------------------------------------------------


def _upper_table(rng: np.random.Generator, n: int) -> np.ndarray:
    lA = np.full((n + 1, n + 1), -np.inf)
    iu = np.triu_indices(n + 1, k=1)
    lA[iu] = rng.normal(-3.0, 2.0, iu[0].size)
    return lA


@pytest.mark.parametrize("seed", range(12))
def test_one_sided_block_errors(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n, k_max, eps = 9, 6, 0.3
    lA = _upper_table(rng, n)
    lA_hat = lA.copy()
    fin = np.isfinite(lA)
    lA_hat[fin] -= rng.uniform(0.0, eps, fin.sum())   # 0 <= l - lhat <= eps
    L, R = dp.forward_backward(lA, n, k_max)
    Lh, Rh = dp.forward_backward(lA_hat, n, k_max)
    for k in range(1, k_max + 1):
        d = Lh[k, n] - L[k, n]
        assert -k * eps - 1e-12 <= d <= 1e-12
    for k in range(1, k_max + 1):
        for k2 in range(1, k_max + 1):
            change = (Lh[k, n] - Lh[k2, n]) - (L[k, n] - L[k2, n])
            assert abs(change) <= max(k, k2) * eps + 1e-12
    for k in range(3, k_max + 1):
        P = dp.boundary_location_posterior(L, R, n, k)
        Ph = dp.boundary_location_posterior(Lh, Rh, n, k)
        for p in range(k - 1):
            m = (P[p] > 0) & (Ph[p] > 0)
            lo = np.log(P[p][m]) - np.log(Ph[p][m])
            assert lo.max() - lo.min() <= k * eps + 1e-9
