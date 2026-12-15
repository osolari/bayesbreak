"""Gaussian BayesBreak family with unknown segment variance (Normal-Inverse-Gamma)."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import gammaln

from ..base import BayesBreakSegmenter
from ..priors import PartitionPriorConfig


class BayesBreakGaussianNIG(BayesBreakSegmenter):
    r"""Piecewise-constant Gaussian segmentation with segment-specific variance.

    Model
    -----
    For segment ``q`` with mean :math:`\mu_q` and variance :math:`\sigma_q^2`,

    .. math::
        y_r \mid \mu_q, \sigma_q^2 \sim \mathcal N(\mu_q, \sigma_q^2 / w_r), \qquad
        \mu_q \mid \sigma_q^2 \sim \mathcal N(\nu, \sigma_q^2 / \kappa_0), \qquad
        \sigma_q^2 \sim \mathrm{IG}(a_0, b_0),

    with known precision multipliers :math:`w_r > 0` (``sample_weight``).
    With :math:`W = \sum w_r`, :math:`S = \sum w_r y_r`, :math:`Q = \sum w_r y_r^2`
    and :math:`m` observations in the block,
    :math:`\kappa_n = \kappa_0 + W`, :math:`\nu_n = (\kappa_0 \nu + S)/\kappa_n`,
    :math:`a_n = a_0 + m/2`, :math:`b_n = b_0 + \tfrac12 (Q + \kappa_0 \nu^2 - \kappa_n \nu_n^2)`,
    the block evidence is

    .. math::
        \log A_{ij} = -\tfrac m2 \log(2\pi) + \tfrac12 \sum \log w_r
            + \tfrac12 \log\frac{\kappa_0}{\kappa_n} + a_0 \log b_0 - a_n \log b_n
            + \log\Gamma(a_n) - \log\Gamma(a_0).

    The segment-mean posterior is Student-t with :math:`2 a_n` degrees of
    freedom, mean :math:`\nu_n` and variance :math:`b_n / ((a_n - 1) \kappa_n)`
    (for :math:`a_n > 1`); a new observation with precision multiplier
    :math:`w_*` has a Student-t predictive with :math:`2 a_n` degrees of
    freedom, location :math:`\nu_n` and squared scale
    :math:`(b_n / a_n)(1/w_* + 1/\kappa_n)`.

    Empirical-Bayes defaults (overridable): :math:`\nu` the weighted mean;
    :math:`\hat\sigma^2` the squared MAD of first differences divided by two;
    :math:`a_0 = 2`, :math:`b_0 = \hat\sigma^2 (a_0 - 1)` so that
    :math:`E[\sigma_q^2] = \hat\sigma^2`; :math:`\kappa_0 = \hat\sigma^2 / \hat\rho^2`
    with :math:`\hat\rho^2` the variance of the observations about :math:`\nu`
    in excess of :math:`\hat\sigma^2` (at least :math:`\hat\sigma^2 / 100`).
    As :math:`a_0 \to \infty` with :math:`b_0 / a_0` fixed the model reduces to
    :class:`BayesBreakGaussian` with :math:`\sigma^2 = b_0 / a_0` and
    :math:`\rho^2 = \sigma^2 / \kappa_0`.
    """

    MOMENT_SIGN_CONTRACT: str = "signed"

    def __init__(
        self,
        k_max: int = 50,
        estimate_hyper: bool = True,
        regression_curve: Literal["none", "fixed_k", "mix_k"] = "none",
        length_prior: Callable[[float], float] | None = None,
        boundary_coordinates: ArrayLike | None = None,
        prior_k: Callable[[int], float] | str | None = None,
        nu: float | None = None,
        kappa0: float | None = None,
        a0: float | None = None,
        b0: float | None = None,
        partition_prior: PartitionPriorConfig | None = None,
    ):
        super().__init__(
            k_max=k_max,
            estimate_hyper=estimate_hyper,
            regression_curve=regression_curve,
            length_prior=length_prior,
            boundary_coordinates=boundary_coordinates,
            prior_k=prior_k,
            partition_prior=partition_prior,
        )
        self.nu = nu
        self.kappa0 = kappa0
        self.a0 = a0
        self.b0 = b0

    def _estimate_hyperparameters(self, y: np.ndarray, sample_weight: np.ndarray) -> dict[str, float]:
        if not self.estimate_hyper:
            missing = [k for k in ("nu", "kappa0", "a0", "b0") if getattr(self, k) is None]
            if missing:
                raise ValueError(f"estimate_hyper=False requires {missing}")
            return {k: float(getattr(self, k)) for k in ("nu", "kappa0", "a0", "b0")}
        w = np.asarray(sample_weight, dtype=float)
        y = np.asarray(y, dtype=float)
        nu = float(np.sum(w * y) / max(float(np.sum(w)), 1e-300))
        d = np.diff(y * np.sqrt(w)) if y.size > 1 else np.zeros(1)
        mad = float(np.median(np.abs(d - np.median(d))))
        s2 = max((1.4826 * mad) ** 2 / 2.0, 1e-12)
        tot = float(np.sum(w * (y - nu) ** 2) / max(float(np.sum(w)), 1e-300))
        rho2 = max(tot - s2, s2 / 100.0)
        a0 = 2.0
        hyper = {"nu": nu, "kappa0": s2 / rho2, "a0": a0, "b0": s2 * (a0 - 1.0)}
        for k in hyper:
            if getattr(self, k) is not None:
                hyper[k] = float(getattr(self, k))
        return hyper

    def _block_stats(self, y, sample_weight):
        n = y.size
        _lp = getattr(self, "likelihood_power_", None)
        a = _lp if (_lp is not None and _lp.size == n) else np.ones(n, dtype=float)
        w = np.asarray(sample_weight, dtype=float)

        def pref(v):
            out = np.zeros(n + 1)
            out[1:] = np.cumsum(v)
            return out

        P = {
            "m": pref(a),
            "W": pref(a * w),
            "S": pref(a * w * y),
            "Q": pref(a * w * y * y),
            "L": pref(a * np.log(np.maximum(w, 1e-300))),
        }
        return {k: v[None, :] - v[:, None] for k, v in P.items()}

    def _compute_block_evidence(self, y: np.ndarray, hyper: dict[str, float], sample_weight: np.ndarray):
        y = np.asarray(y, dtype=float)
        n = y.size
        nu, k0, a0, b0 = hyper["nu"], hyper["kappa0"], hyper["a0"], hyper["b0"]
        T = self._block_stats(y, sample_weight)
        upper = np.triu(np.ones((n + 1, n + 1), dtype=bool), k=1)
        m = np.where(upper, T["m"], 1.0)
        W = np.where(upper, np.maximum(T["W"], 1e-300), 1.0)
        kn = k0 + W
        nun = (k0 * nu + T["S"]) / kn
        an = a0 + 0.5 * m
        bn = b0 + 0.5 * (T["Q"] + k0 * nu * nu - kn * nun * nun)
        bn = np.maximum(bn, 1e-300)
        logA = (
            -0.5 * m * math.log(2.0 * math.pi)
            + 0.5 * T["L"]
            + 0.5 * (math.log(k0) - np.log(kn))
            + a0 * math.log(b0)
            - an * np.log(bn)
            + gammaln(an)
            - math.lgamma(a0)
        )
        lA0 = np.full((n + 1, n + 1), -np.inf)
        lA0[upper] = logA[upper]
        A1 = np.zeros((n + 1, n + 1))
        A1[upper] = nun[upper]
        var = np.where(an > 1.0, bn / (np.maximum(an - 1.0, 1e-300) * kn), np.nan)
        A2 = np.zeros((n + 1, n + 1))
        A2[upper] = (nun * nun + var)[upper]
        self._block_second_moment_ = A2
        return lA0, A1

    def _posterior_params(self, a: int, b: int, y, w):
        nu, k0, a0, b0 = (self.hyper_[k] for k in ("nu", "kappa0", "a0", "b0"))
        _lp = getattr(self, "likelihood_power_", None)
        lp = _lp[a:b] if _lp is not None else np.ones(b - a)
        ww = lp * w[a:b]
        yy = y[a:b]
        W = float(ww.sum())
        S = float((ww * yy).sum())
        Q = float((ww * yy * yy).sum())
        kn = k0 + W
        nun = (k0 * nu + S) / kn
        an = a0 + 0.5 * float(lp.sum())
        bn = b0 + 0.5 * (Q + k0 * nu * nu - kn * nun * nun)
        return nun, kn, an, max(bn, 1e-300)

    def _segment_posterior_mean(self, a, b, y, hyper, sample_weight) -> float:
        nu, k0 = hyper["nu"], hyper["kappa0"]
        _lp = getattr(self, "likelihood_power_", None)
        lp = _lp[a:b] if _lp is not None else np.ones(b - a)
        ww = lp * sample_weight[a:b]
        return float((k0 * nu + float((ww * y[a:b]).sum())) / (k0 + float(ww.sum())))

    def posterior_predictive_logpdf_block(self, *, a: int, b: int, y_new, w_new):
        """Student-t posterior predictive for a new observation in block ``(a, b]``."""

        assert self.hyper_ is not None and self._y_train_ is not None and self.sample_weight_ is not None
        nun, kn, an, bn = self._posterior_params(a, b, self._y_train_, self.sample_weight_)
        w_new = np.maximum(np.asarray(w_new, dtype=float), 1e-12)
        y_new = np.asarray(y_new, dtype=float)
        df = 2.0 * an
        scale2 = (bn / an) * (1.0 / w_new + 1.0 / kn)
        z2 = (y_new - nun) ** 2 / scale2
        return (
            math.lgamma(0.5 * (df + 1.0))
            - math.lgamma(0.5 * df)
            - 0.5 * np.log(df * math.pi * scale2)
            - 0.5 * (df + 1.0) * np.log1p(z2 / df)
        )
