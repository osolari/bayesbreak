"""Gap-based Poisson boundary hazard (manuscript: design-aware priors)."""

import itertools
import math

import numpy as np
import pytest

from bayesbreak import dp
from bayesbreak.design_prior import build_log_prior_table, log_boundary_hazard
from bayesbreak.priors import PartitionPriorConfig, partition_log_prior


def _design():
    x = np.arange(10, dtype=float)
    x[5:] += 7.0  # one large gap between observations 4 and 5 (cut b=5)
    u = np.concatenate(([x[0] - 0.5], 0.5 * (x[:-1] + x[1:]), [x[-1] + 0.5]))
    return x, u


def test_gap_mode_puts_the_gap_on_the_single_cut_it_separates():
    lam = 0.2
    x, u = _design()
    cfg = PartitionPriorConfig(boundary_hazard="poisson", parameters={"poisson_intensity": lam})
    table = build_log_prior_table(10, u, cfg, observation_coordinates=x)
    for b in range(1, 10):
        expected = math.log(math.expm1(lam * (x[b] - x[b - 1])))
        assert table[0, b] == pytest.approx(expected, abs=1e-12)
    # Only the gap cut differs from the unit-spacing value.
    unit = math.log(math.expm1(lam))
    changed = [b for b in range(1, 10) if abs(table[0, b] - unit) > 1e-9]
    assert changed == [5]


def test_cell_mode_keeps_previous_behaviour():
    lam = 0.2
    x, u = _design()
    cfg = PartitionPriorConfig(boundary_hazard="poisson-cell", parameters={"poisson_intensity": lam})
    table = build_log_prior_table(10, u, cfg)
    for b in range(1, 10):
        expected = math.log(math.expm1(lam * (u[b] - u[b - 1])))
        assert table[0, b] == pytest.approx(expected, abs=1e-12)


def test_gap_mode_without_observations_raises():
    _, u = _design()
    cfg = PartitionPriorConfig(boundary_hazard="poisson", parameters={"poisson_intensity": 0.2})
    with pytest.raises(ValueError, match="observation_coordinates"):
        build_log_prior_table(10, u, cfg)
    with pytest.raises(ValueError, match="observation_coordinates"):
        log_boundary_hazard(3, u, cfg)


def test_equal_spacing_gives_identical_tables_for_both_modes():
    x = np.arange(12, dtype=float)
    u = np.arange(13, dtype=float) - 0.5
    gap = PartitionPriorConfig(boundary_hazard="poisson", parameters={"poisson_intensity": 0.3})
    cell = PartitionPriorConfig(boundary_hazard="poisson-cell", parameters={"poisson_intensity": 0.3})
    a = build_log_prior_table(12, u, gap, observation_coordinates=x)
    b = build_log_prior_table(12, u, cell)
    np.testing.assert_array_equal(a, b)


def test_partition_prior_and_dp_normaliser_match_enumeration():
    """C_k from the DP equals the sum of enumerated partition priors (gap mode)."""
    x, u = _design()
    n = 10
    cfg = PartitionPriorConfig(boundary_hazard="poisson", parameters={"poisson_intensity": 0.2})
    table = build_log_prior_table(n, u, cfg, observation_coordinates=x)
    log_C = dp.compute_log_C_k(table, n, 4)
    for k in range(1, 5):
        terms = []
        for cuts in itertools.combinations(range(1, n), k - 1):
            b = (0, *cuts, n)
            terms.append(partition_log_prior(b, u, cfg, observation_coordinates=x))
        ref = np.logaddexp.reduce(terms)
        assert log_C[k] == pytest.approx(ref, abs=1e-10)


def test_estimator_passes_observation_coordinates():
    from bayesbreak import BayesBreakGaussian

    x, _ = _design()
    rng = np.random.default_rng(0)
    y = rng.normal(size=10)
    cfg = PartitionPriorConfig(boundary_hazard="poisson", parameters={"poisson_intensity": 0.2})
    est = BayesBreakGaussian(k_max=3, partition_prior=cfg).fit(x.reshape(-1, 1), y)
    unit = math.log(math.expm1(0.2))
    assert est.log_prior_table_[0, 5] == pytest.approx(math.log(math.expm1(0.2 * 8.0)))
    assert est.log_prior_table_[0, 3] == pytest.approx(unit)
