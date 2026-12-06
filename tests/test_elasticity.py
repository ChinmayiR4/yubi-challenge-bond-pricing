import math

import numpy as np
import pytest

from bondengine.elasticity import (ElasticityError, ElasticityFit, arc_elasticity, fit_constant_elasticity,
                                   revenue_maximizing_price)


def test_exact_data_recovers_elasticity():
    p = np.array([95.0, 98.0, 100.0, 103.0, 106.0])
    q = 400.0 * (p / 100.0) ** -1.7
    fit = fit_constant_elasticity(p, q)
    assert abs(fit.elasticity - 1.7) < 1e-12
    assert abs(fit.demand(100.0) - 400.0) < 1e-9
    assert fit.r_squared > 1 - 1e-12


def test_noisy_data_recovers_elasticity_within_ci():
    rng = np.random.default_rng(123)
    hits = 0
    for _ in range(200):
        p = rng.uniform(90, 110, 40)
        q = 300 * (p / 100) ** -2.2 * np.exp(rng.normal(0, 0.05, 40))
        fit = fit_constant_elasticity(p, q)
        hits += fit.ci95_low <= 2.2 <= fit.ci95_high
    assert hits >= 180          # ~95% coverage expected; allow sampling slack


def test_arc_elasticity_hand_worked():
    # P 100 -> 110 (10/105 = 9.524%), Q 200 -> 180 (-20/190 = -10.526%): e = 10.526/9.524 = 1.10526...
    assert abs(arc_elasticity(100, 200, 110, 180) - (20 / 190) / (10 / 105)) < 1e-15


def test_validation():
    with pytest.raises(ElasticityError):
        fit_constant_elasticity([100, 100, 100], [1, 2, 3])
    with pytest.raises(ElasticityError):
        fit_constant_elasticity([100, -1], [1, 2])
    with pytest.raises(ElasticityError):
        fit_constant_elasticity([100], [1])


def _fit(e, q0=500.0, p0=100.0):
    return ElasticityFit(e, q0, p0, 0.0, e, e, 1.0, 10)


def _revenue(fit, p, supply):
    q = fit.demand(p)
    return p * (min(q, supply) if supply else q)


@pytest.mark.parametrize("e", [0.6, 1.0, 1.5, 3.0])
@pytest.mark.parametrize("supply", [None, 450.0, 520.0])
def test_revenue_optimum_beats_grid(e, supply):
    fit = _fit(e)
    opt = revenue_maximizing_price(fit, 95, 105, supply)
    grid = np.linspace(95, 105, 2001)
    best = max(_revenue(fit, p, supply) for p in grid)
    assert opt.revenue >= best * (1 - 1e-12)
    assert 95 <= opt.price <= 105


def test_elastic_with_supply_picks_clearing_price():
    fit = _fit(2.0)
    opt = revenue_maximizing_price(fit, 90, 110, supply=450.0)
    clearing = 100 * (500 / 450) ** 0.5
    assert math.isclose(opt.price, clearing, rel_tol=1e-14) and math.isclose(opt.quantity, 450.0)


def test_upward_sloping_demand_rejected():
    with pytest.raises(ElasticityError):
        revenue_maximizing_price(_fit(-0.5), 95, 105)
