"""Seeded random bond generator for property tests, parity tests and benchmarks.

Distribution (stated in the benchmark report):
  issue date      uniform over 2000-01-01 .. 2035-12-31
  tenor           uniform 1..360 months, maturity day uniform within its month
  frequency       uniform over {1, 2, 4, 12}
  day count       uniform over the five conventions
  coupon          uniform 0..15% in whole basis points, 5% of bonds zero-coupon
  stub            25% long, 75% short; eom flag 80% on
  settlement      uniform between issue and the day before maturity
  yield           uniform -1%..15% in 0.01bp steps
"""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import numpy as np

from .bond import Bond
from .daycount import DayCount
from .schedule import StubType
from .vectorized import BondBatch, _days_in_month

_EPOCH = date(1970, 1, 1)
_DAY_COUNTS = list(DayCount)


def random_batch(n: int, seed: int = 0):
    """Return (BondBatch, coupon_bp int array, yield_centi_bp int array)."""
    rng = np.random.default_rng(seed)
    start = (date(2000, 1, 1) - _EPOCH).days
    end = (date(2035, 12, 31) - _EPOCH).days
    issue = rng.integers(start, end + 1, n)
    issue_month = issue.astype("datetime64[D]").astype("datetime64[M]").astype(np.int64)
    mat_month = issue_month + rng.integers(1, 361, n)
    dim = _days_in_month(mat_month)
    mat_day = rng.integers(1, 32, n)
    mat_day = np.minimum(mat_day, dim)
    maturity = mat_month.astype("datetime64[M]").astype("datetime64[D]").astype(np.int64) + mat_day - 1
    maturity = np.maximum(maturity, issue + 2)            # at least two days of life
    settlement = issue + (rng.random(n) * (maturity - issue)).astype(np.int64)
    settlement = np.minimum(settlement, maturity - 1)
    coupon_bp = rng.integers(0, 1501, n)
    coupon_bp[rng.random(n) < 0.05] = 0
    yield_cbp = rng.integers(-10_000, 150_001, n)          # hundredths of a basis point
    batch = BondBatch(
        issue=issue, maturity=maturity, settlement=settlement,
        coupon=coupon_bp / 10_000.0,
        frequency=rng.choice(np.array([1, 2, 4, 12]), n),
        day_count=rng.integers(0, 5, n),
        long_stub=rng.random(n) < 0.25,
        eom=rng.random(n) < 0.8,
    )
    return batch, coupon_bp, yield_cbp


def yields_float(yield_cbp: np.ndarray) -> np.ndarray:
    return yield_cbp / 1_000_000.0


def to_bonds(batch: BondBatch, coupon_bp: np.ndarray, rows=None):
    """Materialize Bond objects and settlement dates (for the reference path)."""
    rows = range(len(batch)) if rows is None else rows
    bonds, settles = [], []
    for i in rows:
        bonds.append(Bond(
            bond_id=f"R{i}",
            issue_date=_EPOCH + timedelta(days=int(batch.issue[i])),
            maturity_date=_EPOCH + timedelta(days=int(batch.maturity[i])),
            coupon_rate=Decimal(int(coupon_bp[i])) / 10_000,
            frequency=int(batch.frequency[i]),
            day_count=_DAY_COUNTS[int(batch.day_count[i])],
            stub=StubType.LONG if batch.long_stub[i] else StubType.SHORT,
            eom=bool(batch.eom[i]),
        ))
        settles.append(_EPOCH + timedelta(days=int(batch.settlement[i])))
    return bonds, settles


def yield_decimal(yield_cbp_value) -> Decimal:
    return Decimal(int(yield_cbp_value)) / 1_000_000
