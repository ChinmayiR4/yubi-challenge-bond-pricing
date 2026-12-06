"""Price elasticity of demand for a bond allocation (decision D10).

The brief does not define elasticity, so we use the standard constant-elasticity
demand model for the quantity Q investors bid for at offered price P:

    Q(P) = Q0 * (P / P0) ** (-e)        point elasticity  e = -(dQ/dP) * (P / Q)

Assumptions (stated in SUBMISSION.md): e is constant over the observed price range,
observations are independent, noise is multiplicative (log-normal), and demand
responds only to price (no other drivers). e > 1 is elastic demand, e < 1 inelastic.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np


class ElasticityError(ValueError):
    pass


@dataclass(frozen=True)
class ElasticityFit:
    elasticity: float          # e (positive for normal, downward-sloping demand)
    q0: float                  # fitted demand at the reference price p0
    p0: float                  # reference price: geometric mean of observed prices
    std_error: float           # OLS standard error of e (nan when n == 2)
    ci95_low: float            # e -/+ 1.96 standard errors (normal approximation)
    ci95_high: float
    r_squared: float
    n: int

    def demand(self, price: float) -> float:
        return self.q0 * (price / self.p0) ** (-self.elasticity)

    def to_dict(self) -> dict:
        return asdict(self)


def _check(prices, quantities) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(prices, dtype=np.float64)
    q = np.asarray(quantities, dtype=np.float64)
    if p.shape != q.shape or p.ndim != 1:
        raise ElasticityError("prices and quantities must be 1-D arrays of equal length")
    if len(p) < 2:
        raise ElasticityError("need at least 2 observations")
    if not (np.isfinite(p).all() and np.isfinite(q).all()) or (p <= 0).any() or (q <= 0).any():
        raise ElasticityError("prices and quantities must be finite and > 0 (log-log model)")
    if np.ptp(np.log(p)) == 0:
        raise ElasticityError("all prices are equal; elasticity is not identifiable")
    return p, q


def arc_elasticity(p1: float, q1: float, p2: float, q2: float) -> float:
    """Midpoint (arc) elasticity between two observations, sign convention e > 0."""
    p, q = _check([p1, p2], [q1, q2])
    dq = (q[1] - q[0]) / ((q[1] + q[0]) / 2)
    dp = (p[1] - p[0]) / ((p[1] + p[0]) / 2)
    return float(-dq / dp)


def fit_constant_elasticity(prices, quantities) -> ElasticityFit:
    """OLS on ln Q = a - e * ln(P / p0)."""
    p, q = _check(prices, quantities)
    n = len(p)
    log_p0 = float(np.mean(np.log(p)))
    x = np.log(p) - log_p0                       # centred, so the intercept is ln Q at p0
    yv = np.log(q)
    sxx = float(x @ x)
    slope = float(x @ (yv - yv.mean())) / sxx
    intercept = float(yv.mean())
    resid = yv - (intercept + slope * x)
    ss_res = float(resid @ resid)
    ss_tot = float(((yv - yv.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    se = math.sqrt(ss_res / (n - 2) / sxx) if n > 2 else math.nan
    e = -slope
    return ElasticityFit(e, math.exp(intercept), math.exp(log_p0), se,
                         e - 1.96 * se, e + 1.96 * se, r2, n)


@dataclass(frozen=True)
class RevenueOptimum:
    price: float
    quantity: float            # allocated quantity at that price: min(demand, supply)
    revenue: float
    regime: str


def revenue_maximizing_price(fit: ElasticityFit, p_min: float, p_max: float,
                             supply: float | None = None) -> RevenueOptimum:
    """Price in [p_min, p_max] maximizing P * min(Q(P), supply).

    Above the market-clearing price, revenue is proportional to P**(1 - e):
      e > 1 (elastic):   revenue falls with price -> best is the clearing price
                         (or p_min with no supply cap);
      e < 1 (inelastic): revenue rises with price -> best is p_max;
      e = 1:             revenue is flat above clearing -> clearing price (or p_min).
    Below the clearing price revenue is P * supply, which rises with price.
    """
    if not (0 < p_min <= p_max) or not math.isfinite(p_max):
        raise ElasticityError("need 0 < p_min <= p_max")
    if supply is not None and not (supply > 0 and math.isfinite(supply)):
        raise ElasticityError("supply must be > 0")
    e = fit.elasticity
    if e <= 0:
        raise ElasticityError(f"fitted elasticity {e:.4g} <= 0 (upward-sloping demand); model not applicable")
    clear = fit.p0 * (fit.q0 / supply) ** (1.0 / e) if supply is not None else None

    if e < 1 - 1e-12:
        price, regime = p_max, "inelastic: highest allowed price"
    elif clear is None:
        price = p_min
        regime = "elastic: lowest allowed price" if e > 1 + 1e-12 else "unit elastic: revenue flat, lowest price"
    else:
        price = min(max(clear, p_min), p_max)
        regime = "elastic: market-clearing price" if e > 1 + 1e-12 else "unit elastic: market-clearing price"
        if price != clear:
            regime += " (clipped to bounds)"
    qty = fit.demand(price)
    if supply is not None:
        qty = min(qty, supply)
    return RevenueOptimum(price, qty, price * qty, regime)
