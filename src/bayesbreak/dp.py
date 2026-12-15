r"""Dynamic-programming recursions over contiguous partitions.

The recursions assume the offline-segmentation standing assumption
``ass:standing-offline`` of §``sec:problem`` (finite admissible
segment-count set, finite/positive block evidences on admissible blocks,
segment-parameter conditional independence given a segmentation) and the
product-partition prior of Assumption ``ass:factorizing-prior``.

The recursions are algebraically exact for whatever admissible block-score
matrix is supplied to them. They have the literal Bayesian interpretation
for the data-generating model only when the supplied entries are the true
marginal likelihoods (eq. ``A0``); with surrogate non-conjugate block
scores, the recursions return exact summaries of the surrogate model and
the approximation must be assessed separately through Proposition
``prop:stability``, the per-routine uniform-error bounds
``prop:uniform-bounds`` (under Assumption ``ass:uniform-block-error``),
and the TV-bound conversion of Corollary ``cor:probability-error-conversion``.

Two invariants worth noting:
``Σ_i P(b_i=1|y,k) = k − 1`` (the boundary-event normalization stated
inline in the DP correctness theorem), and the forward/backward
total-evidence identity ``L̃[k_map, n] = R̃[k_map, 0]``
(Proposition ``prop:fb-duality``).

Callers satisfy a simple contract: block routines return finite
``log A^{(0)}_{ij}`` on every admissible block and the sentinel ``-inf`` on
every inadmissible block, the partition-prior normalizer ``log C_k`` is
computed under the same admissibility mask as the score array, and exact and
surrogate scores are not mixed silently within the same matrix.

Given a triangular array of conjugate-block log evidences
``log_block_evidence[i, j] = log A^0_{ij}`` (eq. ``problem-block-evidence``)
this module computes:

- the **sum-product** forward / backward tables (eq. ``LR``),
- the **segment-count posterior** ``P(k|y)`` (eq. ``post-k``),
- the **boundary marginal** ``P(t_p=h|y,k)`` (eq. ``boundary-post``),
- the **boundary-event marginal** ``P(b_i=1|y,k)`` (eq. ``boundary-event``)
  *conditional on a fixed segment count ``k``* — the calibration target,
- the **joint MAP** segmentation via max-sum + backtracking (eq. ``joint-map-k``),
- the **Bayesian regression curve** via the difference-array trick on the
  per-block contributions ``F^{(r)}_{ij}(k)``.

A **design-aware partition prior** ``p(t|k) ∝ ∏_q g(Δ_x(t_{q-1}, t_q))`` is
threaded uniformly through every recursion: callers supply the optional
length-factor table ``log_g[i,j] = log g(Δ_x(i,j))``, the DP absorbs it into
``Ã^{(0)}_{ij} := A^{(0)}_{ij} g(Δ_x(i,j))`` (eq. ``Atilde``), and the
normalizer ``C_k = Σ_t ∏_q g(Δ_x(t_{q-1}, t_q))`` is computed by the same
recursion with ``A ≡ 1`` (eq. ``Ck-general``). The index-uniform default
(``g ≡ 1``) reduces to ``C_k = C(n-1, k-1)``.

Every recursion runs in log space.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from .utils import log_binom, logsumexp

FloatArray = NDArray[np.floating]


# -----------------------------------------------------------------------------
# Length-prior helpers
# -----------------------------------------------------------------------------


def _resolve_log_g(log_g_table: FloatArray | None, n: int) -> FloatArray:
    """Return the ``(n+1, n+1)`` ``log g(Δ)`` table, defaulting to zeros."""

    if log_g_table is None:
        return np.zeros((n + 1, n + 1), dtype=float)
    arr = np.asarray(log_g_table, dtype=float)
    if arr.shape != (n + 1, n + 1):
        raise ValueError(f"log_g_table must have shape ({n + 1}, {n + 1}); got {arr.shape}.")
    return arr


def compute_log_C_k(log_g_table: FloatArray | None, n: int, k_max: int) -> FloatArray:
    r"""Compute ``log C_k`` for ``k = 0, ..., k_max`` under a length-factor prior.

    For ``g ≡ 1`` this returns ``[log binom(n-1, k-1)]``. For arbitrary ``log_g``
    the recursion ``L^{(g)}_{k+1, j} = Σ_h L^{(g)}_{k, h} · g(Δ_x(h, j))`` is run
    in log space; ``log C_k = log L^{(g)}_{k, n}`` (eq. ``Ck-general``).

    Inadmissible blocks (``log g(Δ_x(i, j)) = -inf``) are excluded by the
    same convention used in :func:`forward_backward`; both arrays must
    share their admissibility mask.

    Parameters
    ----------
    log_g_table : ndarray of shape (n+1, n+1) or None
        Pairwise ``log g(Δ_x(i, j))``. ``None`` is the index-uniform shortcut.
    n, k_max : int

    Returns
    -------
    log_C_k : ndarray of shape (k_max + 1,)
        ``log_C_k[0]`` is set to ``-inf`` (no admissible 0-segment partition);
        ``log_C_k[k]`` is ``log C_k`` for ``k = 1, ..., k_max``.
    """

    log_C_k = np.full(k_max + 1, -np.inf, dtype=float)
    if k_max < 1:
        return log_C_k

    if log_g_table is None:
        for k in range(1, k_max + 1):
            log_C_k[k] = log_binom(n - 1, k - 1)
        return log_C_k

    Lg = np.full((k_max + 1, n + 1), -np.inf, dtype=float)
    Lg[0, 0] = 0.0
    log_g = np.asarray(log_g_table, dtype=float)
    for k in range(0, k_max):
        for j in range(k + 1, n + 1):
            h = np.arange(k, j)
            terms = Lg[k, h] + log_g[h, j]
            if terms.size:
                Lg[k + 1, j] = float(logsumexp(terms))

    for k in range(1, k_max + 1):
        log_C_k[k] = float(Lg[k, n])
    return log_C_k


def _resolve_log_p_k(log_p_k: FloatArray | None, k_max: int) -> FloatArray:
    """Resolve the segment-count prior for the low-level recursions.

    ``None`` means a uniform ``p(k)`` on ``k = 1, ..., k_max``. This is a
    property of the prior-free :mod:`bayesbreak.dp` layer only: the
    estimators always pass an explicit ``log_p_k`` resolved from their
    ``prior_k`` argument, whose default is ``"geometric_0.5"``.
    """

    if log_p_k is None:
        return np.full(k_max + 1, -math.log(float(k_max)), dtype=float)
    arr = np.asarray(log_p_k, dtype=float)
    if arr.shape != (k_max + 1,):
        # Tolerate a length-k_max array that omits the k=0 slot.
        if arr.shape == (k_max,):
            full = np.full(k_max + 1, -np.inf, dtype=float)
            full[1:] = arr
            return full
        raise ValueError(f"log_p_k must have shape ({k_max + 1},) or ({k_max},); got {arr.shape}.")
    return arr


# -----------------------------------------------------------------------------
# Sum-product recursions
# -----------------------------------------------------------------------------


def _mask_upper(score: FloatArray) -> FloatArray:
    """Return a copy with everything outside the strict upper triangle at -inf."""

    out = np.array(score, dtype=float, copy=True)
    out[np.tril_indices(out.shape[0])] = -np.inf
    return out


def _lse(a: FloatArray, axis: int) -> FloatArray:
    """``log(sum(exp(a)))`` along ``axis`` with all-``-inf`` slices -> ``-inf``."""

    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        m = np.max(a, axis=axis, keepdims=True)
        finite = np.isfinite(m)
        ms = np.where(finite, m, 0.0)
        s = np.sum(np.exp(a - ms), axis=axis, keepdims=True)
        out = np.where(finite, ms + np.log(s), -np.inf)
    return np.squeeze(out, axis=axis)


def forward_backward(
    log_block_evidence: FloatArray,
    n: int,
    k_max: int,
    *,
    log_g_table: FloatArray | None = None,
    reference: bool = False,
) -> tuple[FloatArray, FloatArray]:
    r"""Forward (prefix) and backward (suffix) sum-product tables.

    With ``Ã^{(0)}_{ij} = A^{(0)}_{ij} g(Δ_x(i, j))`` (length factor absorbed),

    .. math::
        L̃[k, j] = \log\sum_{t \in \mathcal{T}_{k, j}} \prod_{q=1}^k Ã^{(0)}_{t_{q-1} t_q}, \qquad
        R̃[k, i] = \log\sum_{t} \prod_{q=1}^k Ã^{(0)}_{t_{q-1} t_q}.

    The recursions are exact for whatever admissible matrix is supplied here.
    Inadmissible blocks are signaled by ``log A^{(0)}_{ij} = -inf``; the
    same admissibility mask must be used by :func:`compute_log_C_k`.
    ``reference=True`` runs the original element-wise loops (kept for tests;
    the default broadcasts one ``(n+1) x (n+1)`` reduction per ``k``, the same
    ``Theta(k_max n^2)`` arithmetic without the ``O(k_max n)`` Python loop). With
    non-conjugate surrogate scores the recursions return exact summaries of
    the surrogate model; approximation error propagates to global posterior
    odds per Proposition ``prop:stability`` under
    Assumption ``ass:uniform-block-error``.
    """

    L = np.full((k_max + 1, n + 1), -np.inf, dtype=float)
    R = np.full((k_max + 1, n + 1), -np.inf, dtype=float)
    L[0, 0] = 0.0
    R[0, n] = 0.0

    log_g = _resolve_log_g(log_g_table, n)
    score = np.asarray(log_block_evidence, dtype=float) + log_g

    if reference:
        for k in range(0, k_max):
            for j in range(k + 1, n + 1):
                h = np.arange(k, j)
                terms = L[k, h] + score[h, j]
                L[k + 1, j] = float(logsumexp(terms)) if terms.size else -np.inf

        for k in range(0, k_max):
            for i in range(0, n):
                if i > n - 1 - k:
                    continue
                h = np.arange(i + 1, n - k + 1)
                terms = score[i, h] + R[k, h]
                R[k + 1, i] = float(logsumexp(terms)) if terms.size else -np.inf
        return L, R

    # Vectorised: one (n+1) x (n+1) reduction per k. The strict lower
    # triangle and diagonal of ``score`` are -inf, so the reductions over all
    # h automatically restrict to h < j (forward) and h > i (backward).
    score = _mask_upper(score)
    for k in range(0, k_max):
        L[k + 1] = _lse(L[k][:, None] + score, axis=0)
        R[k + 1] = _lse(score + R[k][None, :], axis=1)
    return L, R


def posterior_over_k(
    log_left: FloatArray,
    n: int,
    k_max: int,
    *,
    log_C_k: FloatArray | None = None,
    log_p_k: FloatArray | None = None,
    log_g_table: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray, float]:
    r"""``log P(k|y)``, ``P(k|y)``, and ``log P(y)`` under an arbitrary ``p(k)``.

    Implements eq. ``post-k``: ``P(k|y) ∝ p(k) · L̃_{k, n} / C_k``. Either pass
    ``log_C_k`` directly (if pre-computed) or pass ``log_g_table`` and let this
    routine compute ``log C_k`` via :func:`compute_log_C_k`.

    Returns
    -------
    log_posterior_k : ndarray of shape (k_max,)
    posterior_k : ndarray of shape (k_max,)
    log_evidence : float
        ``log P(y) = logsumexp_k(log p(k) + log P(y|k))``.
    """

    if log_C_k is None:
        log_C_k = compute_log_C_k(log_g_table, n, k_max)
    log_C_k = np.asarray(log_C_k, dtype=float)
    if log_C_k.shape != (k_max + 1,):
        raise ValueError(f"log_C_k must have shape ({k_max + 1},); got {log_C_k.shape}.")

    log_p_k_full = _resolve_log_p_k(log_p_k, k_max)

    log_py_given_k = np.full(k_max, -np.inf, dtype=float)
    for k in range(1, k_max + 1):
        if np.isfinite(log_left[k, n]) and np.isfinite(log_C_k[k]):
            log_py_given_k[k - 1] = log_left[k, n] - log_C_k[k]
    log_unnorm = log_py_given_k + log_p_k_full[1:]
    if not np.any(np.isfinite(log_unnorm)):
        raise RuntimeError("No segment count has finite posterior evidence")
    log_evidence = float(logsumexp(log_unnorm))
    log_posterior_k = log_unnorm - log_evidence
    posterior_k = np.exp(log_posterior_k)
    return log_posterior_k, posterior_k, log_evidence


def boundary_event_marginals_fixed_k(
    log_left: FloatArray,
    log_right: FloatArray,
    n: int,
    k: int,
) -> FloatArray:
    r"""``P(b_i = 1 | y, k) = Σ_{p=1}^{k-1} L̃[p, i] R̃[k-p, i] / L̃[k, n]``.

    Eq. ``boundary-event``. Returns a length-``(n-1)`` vector indexed by
    interior ``i = 1, ..., n-1``. This is the calibration target referenced
    throughout §6.

    The returned vector sums to ``k - 1`` for any fixed ``k`` with positive
    evidence (the boundary-event normalization identity stated inline in the
    DP correctness theorem of §4); that identity is the standard DP
    localization check (see :mod:`tests.test_dp`).
    """

    out = np.zeros(n - 1, dtype=float)
    if k <= 1:
        return out
    denom = float(log_left[k, n])
    if not np.isfinite(denom):
        return out
    for i in range(1, n):
        p = np.arange(1, k)
        terms = log_left[p, i] + log_right[k - p, i] - denom
        out[i - 1] = float(np.exp(logsumexp(terms)))
    return out


def boundary_event_marginals_marginalised(
    log_left: FloatArray,
    log_right: FloatArray,
    log_posterior_k: FloatArray,
    n: int,
    k_max: int,
) -> FloatArray:
    """``P(b_i = 1 | y) = Σ_k P(k|y) · P(b_i = 1 | y, k)``.

    Provided for completeness; the calibration target in §6 is the
    fixed-``k`` version.
    """

    out = np.zeros(n - 1, dtype=float)
    p_k = np.exp(log_posterior_k)
    for k in range(2, k_max + 1):
        if p_k[k - 1] <= 0:
            continue
        out += float(p_k[k - 1]) * boundary_event_marginals_fixed_k(log_left, log_right, n, k)
    return out


def boundary_location_posterior(
    log_left: FloatArray,
    log_right: FloatArray,
    n: int,
    k: int,
) -> FloatArray:
    r"""``P(t_p = h | y, k)`` for all boundaries ``p = 1, ..., k - 1``."""

    out = np.zeros((max(k - 1, 0), n + 1), dtype=float)
    if k <= 1:
        return out
    denom = log_left[k, n]
    for p in range(1, k):
        for h in range(p, n - (k - p) + 1):
            out[p - 1, h] = float(np.exp(log_left[p, h] + log_right[k - p, h] - denom))
    return out


# -----------------------------------------------------------------------------
# Max-sum recursion (joint MAP segmentation)
# -----------------------------------------------------------------------------


def max_sum_segmentation(
    log_block_evidence: FloatArray,
    k: int,
    *,
    log_g_table: FloatArray | None = None,
) -> tuple[list[int], float]:
    r"""Joint MAP boundary vector via max-sum DP + backtracking (§4.4).

    Distinct from :func:`boundary_event_marginals_fixed_k`: ``argmax_t p(t|y,k)``
    is a *joint* optimum and is generally not equal to the vector of marginal
    boundary modes.

    Parameters
    ----------
    log_block_evidence : ndarray of shape (n+1, n+1)
        ``la[i, j]`` from :func:`forward_backward`.
    k : int
        Target segment count.
    log_g_table : ndarray of shape (n+1, n+1), optional
        Optional length-prior table (eq. ``Atilde``). Added to the score.

    Returns
    -------
    boundaries : list of int
    log_joint : float
    """

    la = np.asarray(log_block_evidence, dtype=float)
    if la.ndim != 2 or la.shape[0] != la.shape[1]:
        raise ValueError("log_block_evidence must be square (n+1, n+1).")
    n = la.shape[0] - 1
    if k < 1 or k > n:
        raise ValueError(f"k must satisfy 1 <= k <= {n}; got {k}.")

    log_g = _resolve_log_g(log_g_table, n)
    score = la + log_g

    M = np.full((k + 1, n + 1), -np.inf, dtype=float)
    back = np.full((k + 1, n + 1), -1, dtype=int)
    M[0, 0] = 0.0

    masked = _mask_upper(score)
    with np.errstate(invalid="ignore"):
        for q in range(1, k + 1):
            cand = M[q - 1][:, None] + masked
            arg = np.argmax(cand, axis=0)
            best = cand[arg, np.arange(n + 1)]
            ok = np.isfinite(best)
            M[q, ok] = best[ok]
            back[q, ok] = arg[ok]

    log_joint = float(M[k, n])
    if not np.isfinite(log_joint):
        raise RuntimeError(f"No finite MAP segmentation exists for k={k}.")

    boundaries = [n]
    j = n
    for q in range(k, 0, -1):
        h = int(back[q, j])
        if h < 0:
            raise RuntimeError("Backtracking failed: missing back-pointer.")
        boundaries.append(h)
        j = h
    return sorted(boundaries), log_joint


def marginal_boundary_modes(d1: FloatArray, k_hat: int, n: int) -> list[int]:
    """Top-``k_hat - 1`` marginal boundary positions (diagnostic only).

    This is the *marginal* boundary summary; see :func:`max_sum_segmentation`
    for the joint MAP optimum.
    """

    if k_hat <= 1:
        return [0, n]
    if d1.size != n - 1:
        raise ValueError("boundary score vector must have length n-1.")
    best = np.argsort(d1)[-(k_hat - 1) :]
    picks = np.sort(best + 1)
    return [0, *picks.tolist(), n]


# -----------------------------------------------------------------------------
# Bayesian regression curve
# -----------------------------------------------------------------------------


def bayes_regression_curve_fixed_k(
    log_left: FloatArray,
    log_right: FloatArray,
    log_block_evidence: FloatArray,
    block_first_moment: FloatArray,
    n: int,
    k: int,
    *,
    log_g_table: FloatArray | None = None,
) -> FloatArray:
    r"""Posterior-expected latent signal conditional on ``k`` segments (eq. ``segmom``).

    ``E[mu_t | y, k] = sum_{i <= t < j} P(block (i, j) | y, k) A1_ij`` with the
    segment probabilities of :func:`segment_probabilities_fixed_k` (which carry
    the length factor ``g``); ``A1`` is the raw block posterior mean (``g``
    cancels segment-wise).
    """

    if not np.isfinite(log_left[k, n]):
        return np.full(n, np.nan, dtype=float)
    seg = segment_probabilities_fixed_k(
        log_left, log_right, log_block_evidence, n, k, log_g_table=log_g_table
    )
    return curve_from_segments(seg, block_first_moment, n)


def _bayes_regression_curve_fixed_k_reference(
    log_left: FloatArray,
    log_right: FloatArray,
    log_block_evidence: FloatArray,
    block_first_moment: FloatArray,
    n: int,
    k: int,
    *,
    log_g_table: FloatArray | None = None,
) -> FloatArray:
    r"""Posterior-expected latent signal conditional on ``k`` segments (eq. ``segmom``).

    The length factor ``g(Δ)`` cancels in segment-wise posterior moments
    (Eq. ``segmom-seg``) but does *not* cancel in the curve, where the weight
    of each candidate segmentation depends on ``g``. We therefore form
    ``Ã^{(0)} = A^{(0)} · g`` for the segmentation weights and use the *raw*
    ``A^{(1)}`` for the moment numerator (the ``g`` cancels segment-wise).
    """

    denom = float(log_left[k, n])
    if not np.isfinite(denom):
        return np.full(n, np.nan, dtype=float)

    log_g = _resolve_log_g(log_g_table, n)
    la = np.asarray(log_block_evidence, dtype=float)
    la_tilde = la + log_g

    diff = np.zeros(n + 1, dtype=float)
    for i in range(0, n):
        Li = log_left[0:k, i]
        for j in range(i + 1, n + 1):
            Rj = log_right[k - 1 :: -1, j]
            la_t = float(la_tilde[i, j])
            if not np.isfinite(la_t):
                continue
            log_pseg = float(logsumexp(Li + Rj) + la_t - denom)
            if log_pseg < -745.0:
                continue
            w = math.exp(log_pseg)

            mu_hat = float(block_first_moment[i, j])
            if mu_hat == 0.0 or not np.isfinite(mu_hat):
                continue

            contrib = w * mu_hat
            if contrib != 0.0 and np.isfinite(contrib):
                diff[i] += contrib
                diff[j] -= contrib

    mu = np.cumsum(diff)
    return mu[:n]


def bayes_regression_curve_mixed_k(
    log_left: FloatArray,
    log_right: FloatArray,
    log_block_evidence: FloatArray,
    block_first_moment: FloatArray,
    n: int,
    k_max: int,
    posterior_k: FloatArray,
    *,
    log_g_table: FloatArray | None = None,
) -> FloatArray:
    """``Σ_k P(k|y) · E[μ_t | y, k]`` (eq. discussed after ``segmom``)."""

    seg = segment_probabilities_mixed_k(
        log_left, log_right, log_block_evidence, n, k_max, posterior_k, log_g_table=log_g_table
    )
    return curve_from_segments(seg, block_first_moment, n)


# -----------------------------------------------------------------------------
# Segment (block-cover) probabilities and their uses
# -----------------------------------------------------------------------------


def _segment_probabilities_weighted(
    log_left: FloatArray,
    log_right: FloatArray,
    log_block_evidence: FloatArray,
    n: int,
    log_c: FloatArray,
    log_g_table: FloatArray | None,
) -> FloatArray:
    r"""``sum_k c_k sum_{p=1}^{k} L[p-1, i] A~_ij R[k-p, j]`` for all blocks.

    ``log_c`` has shape ``(k_max + 1,)`` (index 0 unused). With
    ``a = p - 1`` and ``b = k - p`` the double sum factorises as
    ``sum_a L[a, i] Rt[a, j]`` where ``Rt[a, j] = sum_b c_{a+b+1} R[b, j]``,
    so the whole table costs ``O(k_max n^2)`` for any weights ``c``.
    """

    k_max = log_c.shape[0] - 1
    score = _mask_upper(np.asarray(log_block_evidence, dtype=float) + _resolve_log_g(log_g_table, n))
    Rt = np.full((k_max, n + 1), -np.inf, dtype=float)
    for a in range(k_max):
        b = np.arange(0, k_max - a)
        Rt[a] = _lse(log_c[a + b + 1][:, None] + log_right[b, :], axis=0)
    acc = np.full((n + 1, n + 1), -np.inf, dtype=float)
    with np.errstate(invalid="ignore"):
        for a in range(k_max):
            if not (np.any(np.isfinite(log_left[a])) and np.any(np.isfinite(Rt[a]))):
                continue
            acc = np.logaddexp(acc, log_left[a][:, None] + Rt[a][None, :])
        logp = acc + score
    out = np.zeros((n + 1, n + 1), dtype=float)
    fin = np.isfinite(logp)
    out[fin] = np.exp(np.minimum(logp[fin], 0.0))
    return out


def segment_probabilities_fixed_k(
    log_left: FloatArray,
    log_right: FloatArray,
    log_block_evidence: FloatArray,
    n: int,
    k: int,
    *,
    log_g_table: FloatArray | None = None,
) -> FloatArray:
    r"""``P(block (i, j) is a segment | y, k)`` for all ``0 <= i < j <= n``.

    .. math::
        P_{ij}^{(k)} = \frac{\sum_{p=1}^{k} \tilde L[p-1, i]\, \tilde A_{ij}\,
        \tilde R[k-p, j]}{\tilde L[k, n]}.

    Every posterior functional that is additive over segments (curve
    moments, window events, segment-length distributions) is a linear
    functional of this table.
    """

    denom = float(log_left[k, n])
    if not np.isfinite(denom):
        return np.zeros((n + 1, n + 1), dtype=float)
    log_c = np.full(k + 1, -np.inf, dtype=float)
    log_c[k] = -denom
    return _segment_probabilities_weighted(
        log_left, log_right, log_block_evidence, n, log_c, log_g_table
    )


def segment_probabilities_mixed_k(
    log_left: FloatArray,
    log_right: FloatArray,
    log_block_evidence: FloatArray,
    n: int,
    k_max: int,
    posterior_k: FloatArray,
    *,
    log_g_table: FloatArray | None = None,
) -> FloatArray:
    """``Σ_k P(k|y) P(block (i, j) is a segment | y, k)`` in ``O(k_max n^2)``."""

    log_c = np.full(k_max + 1, -np.inf, dtype=float)
    for k in range(1, k_max + 1):
        w = float(posterior_k[k - 1])
        if w > 0.0 and np.isfinite(log_left[k, n]):
            log_c[k] = math.log(w) - float(log_left[k, n])
    return _segment_probabilities_weighted(
        log_left, log_right, log_block_evidence, n, log_c, log_g_table
    )


def curve_from_segments(seg_prob: FloatArray, block_moment: FloatArray, n: int) -> FloatArray:
    r"""``E[f(\mu_t) | y] = \sum_{i \le t < j} P_{ij} M_{ij}`` for ``t = 0..n-1``.

    ``block_moment[i, j]`` is ``E[f(\mu) | y_{i:j}]`` for the block, e.g. the
    posterior mean (first moment) or the posterior second moment.
    """

    W = np.where(seg_prob > 0.0, seg_prob * np.nan_to_num(block_moment), 0.0)
    diff = W.sum(axis=1) - W.sum(axis=0)
    return np.cumsum(diff)[:n]


def window_event_probabilities(seg_prob: FloatArray, n: int, tau: int) -> FloatArray:
    r"""``P(at least one boundary at a cut in [h - tau, h + tau] | y)``.

    Cuts are indexed ``h = 1, ..., n-1`` (cut ``h`` separates observations
    ``h-1`` and ``h``). The window contains no boundary exactly when a single
    segment ``[i, j)`` with ``i <= a - 1`` and ``j >= b + 1`` covers it,
    where ``[a, b]`` is the window clipped to ``[1, n-1]``; the probability
    is therefore one minus a corner sum of the segment-probability table.
    This is exact; summing boundary marginals over the window is not.
    """

    if tau < 0:
        raise ValueError("tau must be nonnegative")
    # Q[i0, j0] = sum_{i <= i0, j >= j0} P[i, j]
    Q = np.cumsum(seg_prob, axis=0)
    Q = np.cumsum(Q[:, ::-1], axis=1)[:, ::-1]
    out = np.zeros(n - 1, dtype=float)
    for h in range(1, n):
        a = max(1, h - tau)
        b = min(n - 1, h + tau)
        out[h - 1] = 1.0 - float(Q[a - 1, b + 1])
    return np.clip(out, 0.0, 1.0)


def max_path_error(
    eps_table: FloatArray,
    k_max: int,
    *,
    finite_mask: FloatArray | None = None,
) -> FloatArray:
    r"""Data-dependent error certificate ``E_k`` for approximate block scores.

    ``E_k = max_t \sum_{q=1}^{k} \varepsilon_{t_{q-1} t_q}`` over admissible
    ``k``-segment partitions, computed by a max-sum recursion on the table of
    per-block absolute score errors ``eps_table[i, j] >= |\hat\ell_{ij} -
    \ell_{ij}|``. Then for every partition ``t`` with ``k`` segments the
    approximate log score differs from the exact one by at most ``E_k``,
    so ``|\log \hat Z_k - \log Z_k| <= E_k`` and the approximate and exact
    count posteriors satisfy ``|\log(\hat p(k|y)/\hat p(k'|y)) -
    \log(p(k|y)/p(k'|y))| <= E_k + E_{k'}``. Returns ``E`` of shape
    ``(k_max + 1,)`` with ``E[0] = 0`` and ``-inf`` where no admissible
    partition exists. ``finite_mask`` (boolean) restricts to admissible
    blocks; by default all ``j > i`` are admissible.
    """

    eps = np.asarray(eps_table, dtype=float)
    n = eps.shape[0] - 1
    if np.any(eps[np.triu_indices(n + 1, k=1)] < 0):
        raise ValueError("eps_table must be nonnegative")
    adm = np.triu(np.ones((n + 1, n + 1), dtype=bool), k=1)
    if finite_mask is not None:
        adm &= np.asarray(finite_mask, dtype=bool)
    score = np.where(adm, eps, -np.inf)
    V = np.full((k_max + 1, n + 1), -np.inf, dtype=float)
    V[0, 0] = 0.0
    for k in range(1, k_max + 1):
        V[k] = np.max(V[k - 1][:, None] + score, axis=0)
    return V[:, n]
