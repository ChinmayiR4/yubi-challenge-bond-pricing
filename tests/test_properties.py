"""Core invariants over randomly generated bonds (spec section 7).

Seeded random generation, so every run checks the same bonds and failures reproduce.
The fast path covers large samples; the Decimal reference path covers smaller ones.
"""

import random
from datetime import date, timedelta
from decimal import Decimal as D

import numpy as np
import pytest

from bondengine.bond import Bond
from bondengine.daycount import DayCount
from bondengine.pricing import cashflow_view, price_from_yield, yield_from_price
from bondengine.risk import analytics
from bondengine.schedule import add_months, is_month_end
from bondengine.synthetic import random_batch, to_bonds, yield_decimal, yields_float
from bondengine.vectorized import BondBatch, price_batch, yield_identifiable

DCS = list(DayCount)


def _subset(batch, rows):
    return BondBatch(**{k: getattr(batch, k)[rows] for k in batch.__dataclass_fields__})


def _on_grid_bond(rng, zero=False):
    """Bond with a regular schedule, settled on a coupon date (w = 1)."""
    f = rng.choice((1, 2, 4, 12))
    step = 12 // f
    maturity = date(rng.randrange(2030, 2070), rng.randrange(1, 13), rng.randrange(1, 29))
    periods = rng.randrange(2, 120)
    roll = is_month_end(maturity)                     # schedule's end-of-month rule (eom=True)
    issue = add_months(maturity, -periods * step, roll)
    settle = add_months(maturity, -rng.randrange(1, periods) * step, roll)
    c = D(0) if zero else D(rng.randrange(1, 1500)) / 10_000
    return Bond("G", issue, maturity, c, f, rng.choice(DCS)), settle


# 1. Round trip ------------------------------------------------------------------

def test_round_trip_reference():
    batch, cbp, ycbp = random_batch(400, seed=501)
    ok = np.flatnonzero(yield_identifiable(batch))
    bonds, settles = to_bonds(batch, cbp, ok)
    for i, b, s in zip(ok, bonds, settles):
        y = yield_decimal(ycbp[i])
        p = price_from_yield(b, s, y).clean
        assert abs(yield_from_price(b, s, p) - y) < D("1e-20")


# 2. Par bond ----------------------------------------------------------------------

def test_par_bond_on_coupon_date_random():
    rng = random.Random(502)
    for _ in range(400):
        b, s = _on_grid_bond(rng)
        assert abs(price_from_yield(b, s, b.coupon_rate).clean - 100) < D("1e-40")


# 3. Monotonicity -------------------------------------------------------------------

def test_price_strictly_decreasing_in_yield():
    batch, _, _ = random_batch(5_000, seed=503)
    batch = _subset(batch, yield_identifiable(batch))
    grid = np.linspace(-0.009, 0.5, 25)
    prices = np.stack([price_batch(batch, y, with_risk=False)["dirty"] for y in grid])
    assert (np.diff(prices, axis=0) < 0).all()


# 4. Zero-coupon closed form ------------------------------------------------------------

def test_zero_coupon_closed_form_random():
    rng = random.Random(504)
    for _ in range(400):
        b, s = _on_grid_bond(rng, zero=True)
        f = b.frequency
        months = (b.maturity_date.year - s.year) * 12 + b.maturity_date.month - s.month
        t = D(months) / 12                      # exact time in years on the coupon grid
        y = D(rng.randrange(-50, 2000)) / 10_000
        expected = D(100) / (1 + y / f) ** (f * t)
        assert abs(price_from_yield(b, s, y).dirty - expected) < D("1e-35")


# 5. Accrued continuity ----------------------------------------------------------------

def test_accrued_zero_on_coupon_date_and_monotone_within_period():
    batch, cbp, _ = random_batch(150, seed=505)
    bonds, _ = to_bonds(batch, cbp)
    for b in bonds:
        cpns = [c for c in b.schedule.coupon_dates if c < b.maturity_date]
        if not cpns or b.coupon_rate == 0:
            continue
        c = cpns[0]
        assert cashflow_view(b, c).accrued == 0
        prev, d = D(-1), max(b.issue_date, c - timedelta(days=40))
        while d < c:
            ai = cashflow_view(b, d).accrued
            assert ai >= prev
            prev, d = ai, d + timedelta(days=1)


def test_dirty_price_continuous_across_coupon_date():
    """Just before a coupon date the dirty price equals (coupon + dirty on the date)
    discounted for at most a few days: no jump once the paid cash flow is added back."""
    batch, cbp, ycbp = random_batch(300, seed=506)
    bonds, _ = to_bonds(batch, cbp)
    checked = 0
    for i, b in enumerate(bonds):
        sched = b.schedule
        inner = [c for c in sched.coupon_dates[:-1] if c - timedelta(days=1) >= b.issue_date]
        if not inner:
            continue
        c = inner[-1]
        y = abs(yield_decimal(ycbp[i]))
        before = price_from_yield(b, c - timedelta(days=1), y).dirty
        on = price_from_yield(b, c, y).dirty
        from bondengine.pricing import coupon_amount
        cf = D(coupon_amount(b, c).numerator) / D(coupon_amount(b, c).denominator)
        # One day is at most 3/28 of a period (30/360 around February), so the discount
        # factor is between (1 + y/f)^(-3/28) and 1.
        upper = cf + on
        lower = upper / (1 + y / b.frequency) ** (D(3) / D(28))
        assert lower - D("1e-30") <= before <= upper + D("1e-30")
        checked += 1
    assert checked > 100


# 9. Determinism ---------------------------------------------------------------------

def test_fast_path_bitwise_deterministic():
    batch, _, ycbp = random_batch(20_000, seed=509)
    a = price_batch(batch, yields_float(ycbp))
    b = price_batch(batch, yields_float(ycbp))
    for k in a:
        assert a[k].tobytes() == b[k].tobytes()


# 10. Convexity sign and zero-coupon duration ----------------------------------------------

def test_convexity_and_duration_positive():
    batch, _, ycbp = random_batch(50_000, seed=510)
    out = price_batch(batch, yields_float(ycbp))
    ok = yield_identifiable(batch)
    assert (out["convexity"][ok] > 0).all()
    assert (out["modified_duration"][ok] > 0).all() and (out["dv01"][ok] > 0).all()
    assert (out["macaulay_duration"] >= 0).all()


@pytest.mark.parametrize("seed", [511, 512])
def test_zero_coupon_duration_equals_time_to_maturity(seed):
    """Mac duration of a zero is its time to maturity t, recovered independently from
    the price alone: compound P = 100 v^(f t) gives f t = ln(100/P) / ln(1 + y/f);
    final period P = 100 / (1 + y t) gives t = (100/P - 1) / y."""
    batch, cbp, ycbp = random_batch(400, seed=seed)
    zero = np.flatnonzero(yield_identifiable(batch))
    batch.coupon[:] = 0.0
    cbp = np.zeros_like(cbp)
    bonds, settles = to_bonds(batch, cbp, zero)
    for i, b, s in zip(zero, bonds, settles):
        y = yield_decimal(ycbp[i])
        if y == 0:
            continue
        a = analytics(b, s, ytm=y)
        f = b.frequency
        if cashflow_view(b, s).periods_remaining >= 2:
            t = (D(100) / a.dirty).ln() / (1 + y / f).ln() / f
        else:
            t = (D(100) / a.dirty - 1) / y
        assert abs(a.macaulay_duration - t) < D("1e-30")
