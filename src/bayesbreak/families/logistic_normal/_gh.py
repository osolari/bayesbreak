"""Gauss--Hermite quadrature for the Bernoulli-logistic block evidence."""

from __future__ import annotations

import math

import numpy as np

from ...utils import logsumexp
from ._util import sigmoid


def gh_moments_block(
    S: np.ndarray,
    N: np.ndarray,
    nu: float,
    rho2: float,
    n_gh: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """GH quadrature for ``logA0`` and posterior moments (per block)."""

    S = np.asarray(S, dtype=float)
    N = np.asarray(N, dtype=float)
    if n_gh < 5:
        raise ValueError("n_gh must be >= 5 for stable quadrature.")

    x, w = np.polynomial.hermite.hermgauss(n_gh)
    theta = nu + math.sqrt(2.0 * rho2) * x  # (n_gh,)

    loglik = np.outer(S, theta) - np.outer(N, np.logaddexp(0.0, theta))
    logw = np.log(w)[None, :]
    log_terms = logw + loglik
    logZ_unnorm = logsumexp(log_terms, axis=1)
    logZ = logZ_unnorm - 0.5 * math.log(math.pi)

    w_norm = np.exp(log_terms - logZ_unnorm[:, None])
    m = w_norm @ theta
    m2 = w_norm @ (theta * theta)
    v = np.maximum(0.0, m2 - m * m)
    p_mean = w_norm @ sigmoid(theta)
    return logZ, m, v, p_mean


def agh_moments_block(
    S: np.ndarray,
    N: np.ndarray,
    nu: float,
    rho2: float,
    n_gh: int,
    *,
    newton_iter: int = 60,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""Adaptive (mode-centred) Gauss--Hermite quadrature per block.

    The nodes are placed at ``theta_hat + sqrt(2) sigma_hat x_k`` where
    ``theta_hat`` maximises ``log N(theta; nu, rho2) + S theta - N log(1+e^theta)``
    and ``sigma_hat^2`` is the inverse negative curvature there. Unlike the
    prior-centred rule in :func:`gh_moments_block`, the error does not grow
    with ``rho2 / sigma_hat^2`` (a prior-centred rule with 120 nodes is off by
    about 1 nat for a 30-observation block when ``rho2`` is about 50).
    """

    S = np.asarray(S, dtype=float)
    N = np.asarray(N, dtype=float)
    if n_gh < 5:
        raise ValueError("n_gh must be >= 5 for stable quadrature.")
    rho2 = max(float(rho2), 1e-12)
    inv_rho2 = 1.0 / rho2

    # Newton on a strictly concave objective; start between prior and data.
    p0 = np.clip((S + 0.5) / (N + 1.0), 1e-6, 1.0 - 1e-6)
    theta = np.log(p0) - np.log1p(-p0)
    for _ in range(newton_iter):
        sg = sigmoid(theta)
        grad = S - N * sg - (theta - nu) * inv_rho2
        hess = -N * sg * (1.0 - sg) - inv_rho2
        step = grad / hess
        theta = theta - np.clip(step, -5.0, 5.0)
        if np.max(np.abs(step)) < 1e-12:
            break
    sg = sigmoid(theta)
    sd = 1.0 / np.sqrt(N * sg * (1.0 - sg) + inv_rho2)

    x, w = np.polynomial.hermite.hermgauss(n_gh)
    nodes = theta[:, None] + math.sqrt(2.0) * sd[:, None] * x[None, :]
    log_g = (
        S[:, None] * nodes
        - N[:, None] * np.logaddexp(0.0, nodes)
        - 0.5 * (nodes - nu) ** 2 * inv_rho2
        - 0.5 * math.log(2.0 * math.pi * rho2)
    )
    log_terms = np.log(w)[None, :] + x[None, :] ** 2 + log_g
    lse = logsumexp(log_terms, axis=1)
    logZ = lse + np.log(math.sqrt(2.0) * sd)
    w_norm = np.exp(log_terms - lse[:, None])
    m = (w_norm * nodes).sum(axis=1)
    m2 = (w_norm * nodes * nodes).sum(axis=1)
    v = np.maximum(0.0, m2 - m * m)
    p_mean = (w_norm * sigmoid(nodes)).sum(axis=1)
    return logZ, m, v, p_mean
