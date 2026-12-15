"""Segment probabilities, mixed marginals, window events, curve moments, certificate.

Each quantity is checked against exhaustive enumeration of partitions.
"""

import itertools
import math

import numpy as np
import pytest

from bayesbreak import BayesBreakBinomial, BayesBreakGaussian, BayesBreakPoisson
from bayesbreak import dp


def _enumerate(est, n):
    """Posterior over all partitions with k <= k_max, from the fitted tables."""
    lA0 = est.log_block_evidence_
    log_g = est.log_g_table_ if est.log_g_table_ is not None else np.zeros_like(lA0)
    k_max = est.k_max
    log_C = dp.compute_log_C_k(est.log_g_table_, n, k_max)
    log_pk = est._build_log_p_k(k_max)
    parts, logw = [], []
    for k in range(1, k_max + 1):
        for cuts in itertools.combinations(range(1, n), k - 1):
            b = (0, *cuts, n)
            s = sum(lA0[i, j] + log_g[i, j] for i, j in zip(b[:-1], b[1:]))
            parts.append(b)
            logw.append(s - log_C[k] + log_pk[k])
    logw = np.array(logw)
    w = np.exp(logw - np.logaddexp.reduce(logw))
    return parts, w


@pytest.mark.parametrize("family", ["gaussian", "poisson", "binomial"])
def test_mixed_quantities_match_enumeration(family):
    rng = np.random.default_rng(11)
    n = 9
    X = np.arange(n, dtype=float).reshape(-1, 1)
    if family == "gaussian":
        y = np.r_[rng.normal(0, 1, 4), rng.normal(2.5, 1, 5)]
        est = BayesBreakGaussian(k_max=4, regression_curve="mix_k").fit(X, y)
    elif family == "poisson":
        y = np.r_[rng.poisson(2, 4), rng.poisson(9, 5)].astype(float)
        est = BayesBreakPoisson(k_max=4, regression_curve="mix_k").fit(X, y)
    else:
        y = np.r_[rng.binomial(12, 0.2, 4), rng.binomial(12, 0.7, 5)].astype(float)
        est = BayesBreakBinomial(k_max=4, n_trials=12, regression_curve="mix_k").fit(X, y)
    parts, w = _enumerate(est, n)
    A1 = est.block_first_moment_ if hasattr(est, "block_first_moment_") else None

    # Mixed boundary marginals.
    ref = np.zeros(n - 1)
    for b, wt in zip(parts, w):
        for c in b[1:-1]:
            ref[c - 1] += wt
    np.testing.assert_allclose(est.boundary_marginals_mixed_, ref, atol=1e-10)

    # Window events for tau = 1, 2.
    for tau in (1, 2):
        ref = np.zeros(n - 1)
        for b, wt in zip(parts, w):
            cuts = set(b[1:-1])
            for h in range(1, n):
                if any(c in cuts for c in range(max(1, h - tau), min(n - 1, h + tau) + 1)):
                    ref[h - 1] += wt
        np.testing.assert_allclose(est.window_event_probabilities(tau), ref, atol=1e-10)

    # Curve mean and sd against enumeration using the family's block moments.
    seg = est.segment_probabilities(mixed=True)
    A2 = est._block_second_moment_
    m1 = np.zeros(n)
    m2 = np.zeros(n)
    for b, wt in zip(parts, w):
        for i, j in zip(b[:-1], b[1:]):
            m1[i:j] += wt * _first_moment(est, i, j)
            m2[i:j] += wt * A2[i, j]
    np.testing.assert_allclose(est.bayes_curve_mean_, m1, atol=1e-9)
    np.testing.assert_allclose(est.bayes_curve_sd_, np.sqrt(np.maximum(m2 - m1 ** 2, 0)), atol=1e-8)
    # Segment-probability rows: every observation is covered by exactly one segment.
    cover = dp.curve_from_segments(seg, np.ones_like(seg), n)
    np.testing.assert_allclose(cover, 1.0, atol=1e-10)


def _first_moment(est, i, j):
    return est._segment_posterior_mean(i, j, est._y_train_, est.hyper_, est.sample_weight_)


def test_conditional_marginals_sum_to_k_minus_one():
    rng = np.random.default_rng(2)
    y = np.r_[rng.normal(0, 1, 30), rng.normal(3, 1, 30), rng.normal(-1, 1, 30)]
    est = BayesBreakGaussian(k_max=6).fit(np.arange(90.0).reshape(-1, 1), y)
    assert est.boundary_marginals_.sum() == pytest.approx(est.k_map_ - 1, abs=1e-8)
    expected = float(np.sum(est.k_posterior_ * (np.arange(1, 7) - 1)))
    assert est.boundary_marginals_mixed_.sum() == pytest.approx(expected, abs=1e-8)


def test_max_path_error_matches_enumeration():
    rng = np.random.default_rng(5)
    n = 8
    eps = np.zeros((n + 1, n + 1))
    eps[np.triu_indices(n + 1, k=1)] = rng.random(n * (n + 1) // 2)
    E = dp.max_path_error(eps, 5)
    for k in range(1, 6):
        best = max(
            sum(eps[i, j] for i, j in zip(b[:-1], b[1:]))
            for cuts in itertools.combinations(range(1, n), k - 1)
            for b in [(0, *cuts, n)]
        )
        assert E[k] == pytest.approx(best, abs=1e-12)


def test_error_certificate_bounds_count_posterior_odds():
    """Perturb an exact table by <= eps per block; odds move by <= E_k + E_k'."""
    rng = np.random.default_rng(9)
    n, k_max = 10, 5
    exact = np.full((n + 1, n + 1), -np.inf)
    tri = np.triu_indices(n + 1, k=1)
    exact[tri] = rng.normal(size=len(tri[0]))
    eps = np.zeros_like(exact)
    eps[tri] = 0.05 * rng.random(len(tri[0]))
    approx = exact.copy()
    approx[tri] += eps[tri] * rng.choice([-1.0, 1.0], size=len(tri[0]))
    E = dp.max_path_error(eps, k_max)
    L1, _ = dp.forward_backward(exact, n, k_max)
    L2, _ = dp.forward_backward(approx, n, k_max)
    lp1, _, _ = dp.posterior_over_k(L1, n, k_max)
    lp2, _, _ = dp.posterior_over_k(L2, n, k_max)
    for k in range(1, k_max + 1):
        assert abs(L2[k, n] - L1[k, n]) <= E[k] + 1e-12
        for kp in range(1, k_max + 1):
            d = abs((lp2[k - 1] - lp2[kp - 1]) - (lp1[k - 1] - lp1[kp - 1]))
            assert d <= E[k] + E[kp] + 1e-12


@pytest.mark.parametrize("seed", range(5))
def test_vectorised_recursions_equal_reference(seed):
    rng = np.random.default_rng(seed)
    n, k_max = 25, 7
    s = np.full((n + 1, n + 1), -np.inf)
    tri = np.triu_indices(n + 1, k=1)
    s[tri] = rng.normal(size=len(tri[0]))
    s[rng.random(s.shape) < 0.15] = -np.inf  # inadmissible blocks
    L1, R1 = dp.forward_backward(s, n, k_max)
    L2, R2 = dp.forward_backward(s, n, k_max, reference=True)
    assert np.array_equal(np.isfinite(L1), np.isfinite(L2))
    assert np.array_equal(np.isfinite(R1), np.isfinite(R2))
    np.testing.assert_allclose(L1[np.isfinite(L2)], L2[np.isfinite(L2)], rtol=0, atol=1e-12)
    np.testing.assert_allclose(R1[np.isfinite(R2)], R2[np.isfinite(R2)], rtol=0, atol=1e-12)
    A1 = np.zeros_like(s)
    A1[tri] = rng.normal(size=len(tri[0]))
    for k in range(1, k_max + 1):
        if np.isfinite(L2[k, n]):
            a = dp.bayes_regression_curve_fixed_k(L1, R1, s, A1, n, k)
            b = dp._bayes_regression_curve_fixed_k_reference(L2, R2, s, A1, n, k)
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
