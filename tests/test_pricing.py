"""Reference-path tests: textbook values, hand-worked examples, solver, risk measures.

Expected values come from textbooks or are derived by hand in the test (dates, w,
cash flows), then evaluated with plain Decimal arithmetic, never from engine output.
"""

from datetime import date
from decimal import Decimal as D, localcontext

import pytest

from bondengine.bond import Bond, SettlementError, SolverError
from bondengine.daycount import DayCount
from bondengine.pricing import accrued_interest, price_from_yield, yield_from_price
from bondengine.risk import analytics
from bondengine.schedule import StubType

US = DayCount.THIRTY_360_US


def bond(issue, maturity, c, f=2, dc=US, **kw):
    return Bond("T", issue, maturity, D(c), f, dc, **kw)


def test_fabozzi_textbook_price():
    # Fabozzi: 20-year 10% semi-annual bond at an 11% yield = $919.77 per $1,000.
    b = bond(date(2020, 1, 15), date(2040, 1, 15), "0.10")
    p = price_from_yield(b, date(2020, 1, 15), D("0.11"))
    assert abs(p.clean - D("91.977")) < D("0.0005")
    assert p.accrued == 0


def test_hand_worked_mid_period_30_360():
    # 6% semi, 30/360 US, settle 15-Apr-2024 inside the 1-Mar-2024 .. 1-Sep-2024 period.
    # days30(15-Apr, 1-Sep) = 4*30 + (1 - 15) = 136 of 180 -> w = 136/180.
    # days30(1-Mar, 15-Apr) = 44 -> accrued = 100 * 0.06 * 44/360.
    b = bond(date(2020, 3, 1), date(2025, 3, 1), "0.06")
    with localcontext() as ctx:
        ctx.prec = 50
        w = D(136) / D(180)
        base = D("1.035")
        dirty = D(3) / base ** w + D(103) / base ** (1 + w)
        ai = D(6) * D(44) / D(360)
    r = price_from_yield(b, date(2024, 4, 15), D("0.07"))
    assert abs(r.dirty - dirty) < D("1e-40")
    assert abs(r.accrued - ai) < D("1e-40")
    assert abs(r.clean - (dirty - ai)) < D("1e-40")


def test_hand_worked_act_360_last_period_simple_interest():
    # 5% semi ACT/360, final period 15-Jul-2025 .. 15-Jan-2026 (184 days); settle 1-Oct-2025.
    # Days to maturity = 106, w = 106/184; final cash flow 102.5 discounted with simple interest.
    b = bond(date(2023, 1, 15), date(2026, 1, 15), "0.05", dc=DayCount.ACT_360)
    with localcontext() as ctx:
        ctx.prec = 50
        w = D(106) / D(184)
        dirty = D("102.5") / (1 + w * D("0.04") / 2)
        ai = D(5) * D(78) / D(360)                 # 15-Jul .. 1-Oct = 78 actual days
    r = price_from_yield(b, date(2025, 10, 1), D("0.04"))
    assert abs(r.dirty - dirty) < D("1e-40")
    assert abs(r.accrued - ai) < D("1e-40")


def test_short_stub_coupon_and_accrued():
    # Issue 15-Jan-2024, first coupon 15-Apr-2024 (short stub), ACT/365F, 8% coupon.
    # Stub coupon = 100 * 0.08 * 91/365 (15-Jan..15-Apr 2024 = 91 days).
    # Settle 15-Feb-2024: quasi period 15-Oct-2023 .. 15-Apr-2024 (183 days), 60 days left.
    b = bond(date(2024, 1, 15), date(2025, 4, 15), "0.08", dc=DayCount.ACT_365F)
    with localcontext() as ctx:
        ctx.prec = 50
        stub = D(8) * D(91) / D(365)
        w = D(60) / D(183)
        v = 1 / D("1.03")
        dirty = stub * v ** w + D(4) * v ** (w + 1) + D(104) * v ** (w + 2)
        ai = D(8) * D(31) / D(365)
    r = price_from_yield(b, date(2024, 2, 15), D("0.06"))
    assert abs(r.dirty - dirty) < D("1e-40")
    assert abs(r.accrued - ai) < D("1e-40")


def test_long_stub_skips_quasi_coupon():
    # Same bond with a long first stub: no payment on 15-Apr-2024; first coupon 15-Oct-2024.
    b = bond(date(2024, 1, 15), date(2025, 4, 15), "0.08", dc=DayCount.ACT_365F, stub=StubType.LONG)
    with localcontext() as ctx:
        ctx.prec = 50
        long_cpn = D(8) * D(274) / D(365)          # 15-Jan-2024 .. 15-Oct-2024 = 274 days
        w = D(60) / D(183)
        v = 1 / D("1.03")
        dirty = long_cpn * v ** (w + 1) + D(104) * v ** (w + 2)
    r = price_from_yield(b, date(2024, 2, 15), D("0.06"))
    assert abs(r.dirty - dirty) < D("1e-40")


@pytest.mark.parametrize("f", [1, 2, 4, 12])
@pytest.mark.parametrize("dc", list(DayCount))
def test_par_bond_on_coupon_date(f, dc):
    b = bond(date(2021, 6, 30), date(2031, 6, 30), "0.0725", f=f, dc=dc)
    r = price_from_yield(b, date(2024, 6, 30), D("0.0725"))
    assert abs(r.clean - 100) < D("1e-40")


def test_zero_coupon_closed_form():
    b = bond(date(2020, 1, 15), date(2030, 1, 15), "0", dc=DayCount.ACT_365F)
    r = price_from_yield(b, date(2020, 1, 15), D("0.06"))
    with localcontext() as ctx:
        ctx.prec = 50
        assert abs(r.dirty - D(100) / D("1.03") ** 20) < D("1e-40")


def test_round_trip_and_solver_methods():
    b = bond(date(2020, 3, 1), date(2050, 3, 1), "0.045")
    for y in ("-0.005", "0", "0.0001", "0.045", "0.12", "0.5", "3"):
        p = price_from_yield(b, date(2024, 5, 17), D(y)).clean
        res = yield_from_price(b, date(2024, 5, 17), p, return_details=True)
        assert abs(res.root - D(y)) < D("1e-25"), (y, res)


def test_solver_rejects_unattainable_price():
    b = bond(date(2020, 3, 1), date(2025, 3, 1), "0.05")
    with pytest.raises(SolverError):
        yield_from_price(b, date(2024, 5, 17), D("1e9"))


def test_settlement_outside_life_rejected():
    b = bond(date(2020, 3, 1), date(2025, 3, 1), "0.05")
    for s in (date(2025, 3, 1), date(2026, 1, 1), date(2020, 2, 28)):
        with pytest.raises(SettlementError):
            price_from_yield(b, s, D("0.05"))


def test_accrued_zero_on_coupon_date_and_full_before():
    b = bond(date(2020, 3, 1), date(2025, 3, 1), "0.06")
    assert accrued_interest(b, date(2024, 3, 1)) == 0
    assert accrued_interest(b, date(2024, 2, 29)) == D(6) * D(178) / D(360)  # 30/360 US: 360 - 7*30 + (29 - 1) = 178


# ------------------------------------------------------------------ risk

def _finite_diff(b, s, y, h=D("1e-12")):
    up = price_from_yield(b, s, y + h).dirty
    dn = price_from_yield(b, s, y - h).dirty
    mid = price_from_yield(b, s, y).dirty
    return (up - dn) / (2 * h), (up - 2 * mid + dn) / (h * h)


@pytest.mark.parametrize("settle", [date(2024, 4, 15), date(2024, 9, 1), date(2024, 12, 20)])
def test_risk_matches_finite_differences(settle):
    # Last settle date is in the final, simple-interest period.
    b = bond(date(2020, 3, 1), date(2025, 3, 1), "0.06")
    y = D("0.07")
    a = analytics(b, settle, ytm=y)
    d1, d2 = _finite_diff(b, settle, y)
    assert abs(a.modified_duration - (-d1 / a.dirty)) < D("1e-15")
    assert abs(a.convexity - d2 / a.dirty) < D("1e-6")
    assert abs(a.dv01 - (-d1 / 10000)) < D("1e-18")


def test_macaulay_and_modified_relationship():
    b = bond(date(2020, 3, 1), date(2035, 3, 1), "0.05")
    a = analytics(b, date(2024, 4, 15), ytm=D("0.06"))
    assert abs(a.modified_duration - a.macaulay_duration / D("1.03")) < D("1e-40")


def test_zero_coupon_duration_equals_maturity():
    b = bond(date(2020, 1, 15), date(2030, 1, 15), "0", dc=DayCount.ACT_365F)
    a = analytics(b, date(2020, 1, 15), ytm=D("0.06"))
    assert abs(a.macaulay_duration - 10) < D("1e-40")
    assert a.convexity > 0


def test_analytics_from_price_matches_from_yield():
    b = bond(date(2020, 3, 1), date(2030, 3, 1), "0.05", f=4, dc=DayCount.ACT_ACT_ISDA)
    s = date(2024, 7, 9)
    a1 = analytics(b, s, ytm=D("0.0634"))
    a2 = analytics(b, s, clean_price=a1.clean)
    assert abs(a2.ytm - D("0.0634")) < D("1e-25")
    assert a2.solver_method in ("newton", "brent") and a2.solver_iterations > 0
    assert abs(a2.dv01 - a1.dv01) < D("1e-20")
