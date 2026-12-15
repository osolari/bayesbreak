"""Beta-Binomial-mean BayesBreak family (overdispersed counts, 1-D quadrature)."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import gammaln

from ..base import BayesBreakSegmenter
from ..priors import PartitionPriorConfig
from ..utils import logsumexp


class BayesBreakBetaBinomialMean(BayesBreakSegmenter):
    r"""Piecewise-constant mean for overdispersed binomial counts.

    Model
    -----
    For segment ``q`` with mean :math:`\mu_q \in (0, 1)` and observation ``r``
    with ``N_r`` trials,

    .. math::
        y_r \mid \mu_q \sim \mathrm{BetaBin}(N_r, \phi\mu_q, \phi(1-\mu_q)), \qquad
        \mu_q \sim \mathrm{Beta}(a_0, b_0).

    :math:`\phi > 0` is a shared overdispersion (concentration) parameter;
    :math:`\phi \to \infty` recovers the Binomial model. The block evidence is
    the one-dimensional integral over :math:`\mu`, evaluated by the trapezoid
    rule on ``n_quad`` nodes equally spaced in :math:`\operatorname{logit}\mu`
    over ``[-logit_range, logit_range]`` (prefix sums over observations make
    every block cost ``O(n_quad)``).

    ``phi`` may be a positive number or ``"ml"``: then :math:`\phi` is chosen
    by type-II maximum likelihood over ``phi_grid`` using the full
    segmentation evidence :math:`p(y \mid \phi)` (a moment estimator would need
    a segmentation it does not have); the profile is stored in
    ``phi_profile_``.
    """

    MOMENT_SIGN_CONTRACT: str = "positive"

    def __init__(
        self,
        k_max: int = 50,
        n_trials: int | float | ArrayLike = 1,
        phi: float | Literal["ml"] = "ml",
        phi_grid: Sequence[float] = (2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 1000.0),
        a0: float = 1.0,
        b0: float = 1.0,
        n_quad: int = 600,
        logit_range: float = 9.0,
        regression_curve: Literal["none", "fixed_k", "mix_k"] = "none",
        length_prior: Callable[[float], float] | None = None,
        boundary_coordinates: ArrayLike | None = None,
        prior_k: Callable[[int], float] | str | None = None,
        partition_prior: PartitionPriorConfig | None = None,
    ):
        super().__init__(
            k_max=k_max,
            estimate_hyper=False,
            regression_curve=regression_curve,
            length_prior=length_prior,
            boundary_coordinates=boundary_coordinates,
            prior_k=prior_k,
            partition_prior=partition_prior,
        )
        self.n_trials = n_trials
        self.phi = phi
        self.phi_grid = phi_grid
        self.a0 = a0
        self.b0 = b0
        self.n_quad = n_quad
        self.logit_range = logit_range

    # -- fitting with optional type-II ML for phi ---------------------------
    def fit(self, X, y, **kwargs):
        if self.phi != "ml":
            self._phi_value_ = float(self.phi)
            return super().fit(X, y, **kwargs)
        profile = []
        for phi in self.phi_grid:
            self._phi_value_ = float(phi)
            super().fit(X, y, **kwargs)
            profile.append((float(phi), float(self.log_evidence_)))
        best = max(profile, key=lambda t: t[1])[0]
        self._phi_value_ = best
        super().fit(X, y, **kwargs)
        self.phi_profile_ = profile
        self.phi_ = best
        return self

    def _trials_array(self, n: int) -> np.ndarray:
        if np.isscalar(self.n_trials):
            return np.full(n, float(self.n_trials))
        arr = np.asarray(self.n_trials, dtype=float)
        if arr.shape != (n,):
            raise ValueError(f"n_trials must be scalar or shape ({n},)")
        return arr

    def _estimate_hyperparameters(self, y, sample_weight):
        n_full = int(getattr(self, "n_", y.size))
        self._n_arr_ = self._trials_array(n_full)
        return {"a0": float(self.a0), "b0": float(self.b0), "phi": float(self._phi_value_)}

    def _grid(self):
        t = np.linspace(-self.logit_range, self.logit_range, int(self.n_quad))
        mu = 1.0 / (1.0 + np.exp(-t))
        h = t[1] - t[0]
        # d mu = mu (1 - mu) dt; trapezoid weights in t
        w = np.full(t.size, h)
        w[0] = w[-1] = 0.5 * h
        log_w = np.log(w) + np.log(mu) + np.log1p(-mu)
        return mu, log_w

    def _compute_block_evidence(self, y, hyper, sample_weight):
        y = np.asarray(y, dtype=float)
        n = y.size
        N = self._n_arr_
        _lp = getattr(self, "likelihood_power_", None)
        a = _lp if (_lp is not None and _lp.size == n) else np.ones(n)
        a = a * np.asarray(sample_weight, dtype=float)
        a0, b0, phi = hyper["a0"], hyper["b0"], hyper["phi"]
        mu, log_w = self._grid()
        log_prior = (a0 - 1.0) * np.log(mu) + (b0 - 1.0) * np.log1p(-mu) - (
            math.lgamma(a0) + math.lgamma(b0) - math.lgamma(a0 + b0)
        )
        al = phi * mu
        be = phi * (1.0 - mu)
        # per (g, r) part: lgamma(y+al) + lgamma(N-y+be) - lgamma(al) - lgamma(be)
        G = mu.size
        per = (
            gammaln(y[None, :] + al[:, None])
            + gammaln((N - y)[None, :] + be[:, None])
            - gammaln(al)[:, None]
            - gammaln(be)[:, None]
        ) * a[None, :]
        P = np.zeros((G, n + 1))
        P[:, 1:] = np.cumsum(per, axis=1)
        const = a * (
            gammaln(N + 1.0) - gammaln(y + 1.0) - gammaln(N - y + 1.0) + math.lgamma(phi) - gammaln(N + phi)
        )
        C = np.zeros(n + 1)
        C[1:] = np.cumsum(const)
        base = (log_prior + log_w)[:, None]
        lA0 = np.full((n + 1, n + 1), -np.inf)
        A1 = np.zeros((n + 1, n + 1))
        A2 = np.zeros((n + 1, n + 1))
        for i in range(n):
            j = np.arange(i + 1, n + 1)
            li = base + P[:, j] - P[:, i : i + 1]
            lse = logsumexp(li, axis=0)
            lA0[i, j] = lse + (C[j] - C[i])
            wn = np.exp(li - lse[None, :])
            A1[i, j] = (wn * mu[:, None]).sum(axis=0)
            A2[i, j] = (wn * (mu * mu)[:, None]).sum(axis=0)
        self._block_second_moment_ = A2
        return lA0, A1

    def _segment_posterior_mean(self, a, b, y, hyper, sample_weight) -> float:
        lA0, A1 = self._block_moment_single(a, b, y, hyper, sample_weight)
        return A1

    def _block_moment_single(self, a, b, y, hyper, sample_weight):
        mu, log_w = self._grid()
        a0, b0, phi = hyper["a0"], hyper["b0"], hyper["phi"]
        N = self._n_arr_[a:b]
        yy = np.asarray(y[a:b], dtype=float)
        _lp = getattr(self, "likelihood_power_", None)
        lp = (_lp[a:b] if _lp is not None else np.ones(b - a)) * sample_weight[a:b]
        al = phi * mu
        be = phi * (1.0 - mu)
        ll = (
            (gammaln(yy[None, :] + al[:, None]) + gammaln((N - yy)[None, :] + be[:, None])
             - gammaln(al)[:, None] - gammaln(be)[:, None]) * lp[None, :]
        ).sum(axis=1)
        lp_mu = (a0 - 1.0) * np.log(mu) + (b0 - 1.0) * np.log1p(-mu) + log_w + ll
        lse = float(logsumexp(lp_mu))
        wn = np.exp(lp_mu - lse)
        return lse, float((wn * mu).sum())

    def posterior_predictive_logpdf_block(self, *, a: int, b: int, y_new, w_new):
        """Predictive for new counts ``y_new`` with ``w_new`` trials in block ``(a, b]``."""

        assert self.hyper_ is not None and self._y_train_ is not None
        mu, log_w = self._grid()
        a0, b0, phi = self.hyper_["a0"], self.hyper_["b0"], self.hyper_["phi"]
        N = self._n_arr_[a:b]
        yy = self._y_train_[a:b]
        _lp = getattr(self, "likelihood_power_", None)
        lp = (_lp[a:b] if _lp is not None else np.ones(b - a)) * self.sample_weight_[a:b]
        al = phi * mu
        be = phi * (1.0 - mu)
        ll = (
            (gammaln(yy[None, :] + al[:, None]) + gammaln((N - yy)[None, :] + be[:, None])
             - gammaln(al)[:, None] - gammaln(be)[:, None]) * lp[None, :]
        ).sum(axis=1)
        lpost = (a0 - 1.0) * np.log(mu) + (b0 - 1.0) * np.log1p(-mu) + log_w + ll
        lpost = lpost - float(logsumexp(lpost))
        s = np.asarray(y_new, dtype=float)
        t = np.asarray(w_new, dtype=float)
        lpmf = (
            gammaln(t + 1.0)[None, :] - gammaln(s + 1.0)[None, :] - gammaln(t - s + 1.0)[None, :]
            + gammaln(s[None, :] + al[:, None]) + gammaln((t - s)[None, :] + be[:, None])
            - gammaln(al)[:, None] - gammaln(be)[:, None]
            + math.lgamma(phi) - gammaln(t + phi)[None, :]
        )
        return logsumexp(lpost[:, None] + lpmf, axis=0)
