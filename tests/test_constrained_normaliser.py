"""Normalised priors under hard constraints (minimum segment length).

C_k computed by the DP with a 0/1 cohesion table equals the number of
admissible partitions, and the fitted evidence equals enumeration under the
constraint. This is the computational counterpart of the statement that
Bayes factors between normalised constrained partition priors are valid.
"""

import itertools
import math

import numpy as np
import pytest

from bayesbreak import BayesBreakGaussian, dp


def _min_length_table(n, m):
    t = np.full((n + 1, n + 1), -np.inf)
    for i in range(n):
        for j in range(i + m, n + 1):
            t[i, j] = 0.0
    return t


@pytest.mark.parametrize("m", [1, 2, 3])
@pytest.mark.parametrize("n", [6, 9, 11])
def test_C_k_counts_admissible_partitions(n, m):
    table = _min_length_table(n, m)
    k_max = n // m
    log_C = dp.compute_log_C_k(table, n, k_max)
    for k in range(1, k_max + 1):
        count = sum(
            1
            for cuts in itertools.combinations(range(1, n), k - 1)
            if all(b - a >= m for a, b in zip((0, *cuts), (*cuts, n)))
        )
        assert math.exp(log_C[k]) == pytest.approx(count, rel=1e-12)


@pytest.mark.parametrize("m", [1, 2, 3])
def test_constrained_evidence_matches_enumeration(m):
    rng = np.random.default_rng(m)
    n = 10
    y = np.r_[rng.normal(0, 1, 5), rng.normal(2, 1, 5)]
    X = np.arange(n, dtype=float).reshape(-1, 1)
    est = BayesBreakGaussian(
        k_max=4, length_prior=lambda d, m=m: 1.0 if d >= m - 1e-9 else 0.0
    ).fit(X, y)
    lA0 = est.log_block_evidence_
    table = _min_length_table(n, m)
    log_pk = est._build_log_p_k(4)
    terms = []
    for k in range(1, 5):
        adm = [
            (0, *c, n)
            for c in itertools.combinations(range(1, n), k - 1)
            if all(b - a >= m for a, b in zip((0, *c), (*c, n)))
        ]
        if not adm:
            continue
        logZ = np.logaddexp.reduce([sum(lA0[i, j] for i, j in zip(b[:-1], b[1:])) for b in adm])
        terms.append(log_pk[k] + logZ - math.log(len(adm)))
    assert est.log_evidence_ == pytest.approx(np.logaddexp.reduce(terms), abs=1e-9)
