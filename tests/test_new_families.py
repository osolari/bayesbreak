"""Normal-Inverse-Gamma Gaussian and Beta-Binomial-mean families."""

import math

import numpy as np
import pytest
from scipy import integrate, stats
from scipy.special import gammaln

from bayesbreak import (
    BayesBreakBetaBinomialMean,
    BayesBreakBinomial,
    BayesBreakGaussian,
    BayesBreakGaussianNIG,
)


def _nig_block_ref(y, w, nu, k0, a0, b0):
    """2-D quadrature of int int prod N(y|mu, s2/w) N(mu|nu, s2/k0) IG(s2|a0,b0)."""

    def inner(mu, s2):
        ll = np.sum(stats.norm.logpdf(y, mu, np.sqrt(s2 / w)))
        lp = stats.norm.logpdf(mu, nu, math.sqrt(s2 / k0)) + stats.invgamma.logpdf(s2, a0, scale=b0)
        return math.exp(ll + lp + shift)

    s2_hat = max(np.var(y), 1e-3)
    shift = -float(np.sum(stats.norm.logpdf(y, y.mean(), math.sqrt(s2_hat))))
    val, _ = integrate.dblquad(
        lambda mu, s2: inner(mu, s2), 1e-4, 50.0, lambda s2: y.mean() - 15, lambda s2: y.mean() + 15,
        epsabs=1e-13, epsrel=1e-10,
    )
    return math.log(val) - shift


def test_nig_block_evidence_matches_2d_quadrature():
    rng = np.random.default_rng(0)
    y = rng.normal(1.0, 1.3, size=6)
    w = rng.uniform(0.5, 2.0, size=6)
    est = BayesBreakGaussianNIG(k_max=2, estimate_hyper=False, nu=0.5, kappa0=0.3, a0=3.0, b0=2.0)
    est.fit(np.arange(6.0).reshape(-1, 1), y, sample_weight=w)
    ref = _nig_block_ref(y, w, 0.5, 0.3, 3.0, 2.0)
    assert est.log_block_evidence_[0, 6] == pytest.approx(ref, abs=2e-6)


def test_nig_reduces_to_known_variance_gaussian():
    rng = np.random.default_rng(1)
    y = np.r_[rng.normal(0, 1, 20), rng.normal(2, 1, 20)]
    X = np.arange(40.0).reshape(-1, 1)
    s2, k0 = 1.3, 0.25
    a0 = 1e8
    nig = BayesBreakGaussianNIG(k_max=4, estimate_hyper=False, nu=0.0, kappa0=k0, a0=a0, b0=s2 * a0)
    g = BayesBreakGaussian(k_max=4, estimate_hyper=False, nu=0.0, rho2=s2 / k0, sigma2=s2)
    nig.fit(X, y)
    g.fit(X, y)
    tri = np.triu_indices(41, k=1)
    np.testing.assert_allclose(nig.log_block_evidence_[tri], g.log_block_evidence_[tri], atol=1e-5)


def test_nig_predictive_integrates_to_one():
    rng = np.random.default_rng(2)
    y = rng.normal(0, 2, 30)
    est = BayesBreakGaussianNIG(k_max=3).fit(np.arange(30.0).reshape(-1, 1), y)
    grid = np.linspace(-60, 60, 200001)
    dens = np.exp(est.posterior_predictive_logpdf_block(a=0, b=30, y_new=grid, w_new=np.ones_like(grid)))
    assert np.trapezoid(dens, grid) == pytest.approx(1.0, abs=1e-6)


def _betabin_block_ref(y, N, phi, a0, b0):
    def f(mu):
        al, be = phi * mu, phi * (1 - mu)
        ll = np.sum(
            gammaln(N + 1) - gammaln(y + 1) - gammaln(N - y + 1)
            + gammaln(y + al) + gammaln(N - y + be) - gammaln(N + phi)
            - gammaln(al) - gammaln(be) + gammaln(phi)
        )
        return math.exp(ll + stats.beta.logpdf(mu, a0, b0) + shift)

    shift = 0.0
    m = (y.sum() + 0.5) / (N.sum() + 1)
    shift = -math.log(max(f(m), 1e-300))
    val, _ = integrate.quad(f, 0, 1, epsabs=1e-14, epsrel=1e-12, limit=500, points=[m])
    return math.log(val) - shift


def _betabin_block_dense_ref(y, N, phi, a0, b0):
    """Trapezoid rule in mu on a dense grid over the region holding the integrand.

    Used where the integrand is too narrow for adaptive quadrature to locate
    reliably (many reads per block).
    """

    def logf(mu):
        al, be = phi * mu[:, None], phi * (1 - mu[:, None])
        ll = np.sum(
            gammaln(N + 1) - gammaln(y + 1) - gammaln(N - y + 1)
            + gammaln(y + al) + gammaln(N - y + be) - gammaln(N + phi)
            - gammaln(al) - gammaln(be) + gammaln(phi),
            axis=1,
        )
        return ll + stats.beta.logpdf(mu, a0, b0)

    coarse = np.linspace(1e-7, 1 - 1e-7, 20001)
    lc = logf(coarse)
    keep = np.nonzero(lc > lc.max() - 60.0)[0]
    lo = coarse[max(keep[0] - 1, 0)]
    hi = coarse[min(keep[-1] + 1, coarse.size - 1)]
    fine = np.linspace(lo, hi, 200001)
    lf = logf(fine)
    h = fine[1] - fine[0]
    w = np.full(fine.size, math.log(h))
    w[[0, -1]] += math.log(0.5)
    return float(np.logaddexp.reduce(lf + w))


@pytest.mark.parametrize("phi", [3.0, 30.0])
def test_betabinomial_block_evidence_matches_quadrature(phi):
    rng = np.random.default_rng(3)
    N = rng.integers(5, 60, size=12).astype(float)
    mu = rng.beta(2, 5)
    p = rng.beta(phi * mu, phi * (1 - mu), size=12)
    y = rng.binomial(N.astype(int), p).astype(float)
    est = BayesBreakBetaBinomialMean(k_max=2, n_trials=N, phi=phi, a0=1.5, b0=2.0)
    est.fit(np.arange(12.0).reshape(-1, 1), y)
    ref = _betabin_block_ref(y, N, phi, 1.5, 2.0)
    assert est.log_block_evidence_[0, 12] == pytest.approx(ref, abs=1e-6)


def test_betabinomial_large_phi_recovers_binomial():
    rng = np.random.default_rng(4)
    N = rng.integers(10, 40, size=15).astype(float)
    y = rng.binomial(N.astype(int), 0.3).astype(float)
    X = np.arange(15.0).reshape(-1, 1)
    bb = BayesBreakBetaBinomialMean(k_max=3, n_trials=N, phi=1e7, a0=1.0, b0=1.0, n_quad=4000, logit_range=12)
    bi = BayesBreakBinomial(k_max=3, n_trials=N, estimate_hyper=False, alpha=1.0, beta=1.0)
    bb.fit(X, y)
    bi.fit(X, y)
    tri = np.triu_indices(16, k=1)
    np.testing.assert_allclose(bb.log_block_evidence_[tri], bi.log_block_evidence_[tri], atol=2e-3)


def test_betabinomial_phi_profile_recovers_generating_value():
    rng = np.random.default_rng(5)
    n = 300
    N = rng.integers(20, 80, size=n).astype(float)
    mu = np.r_[np.full(150, 0.2), np.full(150, 0.7)]
    phi_true = 10.0
    p = rng.beta(phi_true * mu, phi_true * (1 - mu))
    y = rng.binomial(N.astype(int), p).astype(float)
    est = BayesBreakBetaBinomialMean(k_max=4, n_trials=N, phi="ml", phi_grid=(2.0, 5.0, 10.0, 20.0, 50.0, 200.0), n_quad=300)
    est.fit(np.arange(float(n)).reshape(-1, 1), y)
    assert est.phi_ == 10.0
    assert est.k_map_ == 2


@pytest.mark.parametrize(("phi", "tol"), [(5.0, 1e-6), (1000.0, 5e-3)])
def test_betabinomial_default_grid_resolves_high_coverage_blocks(phi, tol):
    """Default quadrature (600 logit nodes on [-9, 9]) on methylation-like coverage.

    Near-binomial blocks (large phi, many reads) have the narrowest integrands;
    there the default grid is accurate to a few 1e-3 nats per block.
    """
    rng = np.random.default_rng(6)
    n = 200
    N = rng.integers(10, 200, size=n).astype(float)
    p = rng.beta(phi * 0.8, phi * 0.2, size=n)
    y = rng.binomial(N.astype(int), p).astype(float)
    est = BayesBreakBetaBinomialMean(k_max=2, n_trials=N, phi=phi)
    est.fit(np.arange(float(n)).reshape(-1, 1), y)
    for i, j in ((0, n), (0, 20), (150, n)):
        ref = _betabin_block_dense_ref(y[i:j], N[i:j], phi, 1.0, 1.0)
        assert est.log_block_evidence_[i, j] == pytest.approx(ref, abs=tol)
