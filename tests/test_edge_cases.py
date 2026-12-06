"""Edge cases from spec section 7 and input validation (D12: raise typed errors)."""

from datetime import date
from pathlib import Path
from decimal import Decimal as D

import pytest

from bondengine.bond import (Bond, BondValidationError, SettlementError, SolverError, request_from_record)
from bondengine.calendar import WEEKENDS, BusinessDayConvention as BDC, Calendar
from bondengine.daycount import DayCount
from bondengine.pricing import cashflow_view, price_from_yield, yield_from_price
from bondengine.risk import analytics
from bondengine.vectorized import BondBatch, price_batch

US = DayCount.THIRTY_360_US
HOLIDAYS = Path(__file__).resolve().parent.parent / "data" / "holidays"


def mk(issue, maturity, c="0.05", f=2, dc=US, **kw):
    return Bond("E", issue, maturity, D(c), f, dc, **kw)


def test_one_day_before_maturity():
    b = mk(date(2024, 12, 9), date(2026, 12, 9), f=1, dc=DayCount.ACT_365F)
    r = price_from_yield(b, date(2026, 12, 8), D("0.05"))
    expected = D(105) / (1 + D(1) / D(365) * D("0.05"))     # w = 1/365, simple interest
    assert abs(r.dirty - expected) < D("1e-40")
    assert r.accrued == D(5) * D(364) / D(365)


@pytest.mark.parametrize("settle", [date(2026, 12, 9), date(2027, 1, 1)])
def test_settlement_on_or_after_maturity_rejected(settle):
    b = mk(date(2024, 12, 9), date(2026, 12, 9))
    with pytest.raises(SettlementError):
        price_from_yield(b, settle, D("0.05"))


def test_zero_yield_price_is_sum_of_cash_flows():
    b = mk(date(2021, 3, 1), date(2031, 3, 1), c="0.06")
    r = price_from_yield(b, date(2026, 12, 8), D(0))
    assert r.dirty == D(3) * 9 + 100                          # 9 coupons left + principal


def test_negative_yield_price_above_undiscounted_flows():
    b = mk(date(2021, 3, 1), date(2031, 3, 1), c="0.001", f=1)
    r = price_from_yield(b, date(2026, 12, 8), D("-0.005"))
    assert r.dirty > D("0.1") * 5 + 100


def test_very_high_yield_and_solver_bracket():
    b = mk(date(2021, 3, 1), date(2031, 3, 1), c="0.06")
    p = price_from_yield(b, date(2026, 12, 8), D("9.5")).clean
    assert p > 0
    assert abs(yield_from_price(b, date(2026, 12, 8), p) - D("9.5")) < D("1e-20")
    z = mk(date(2021, 3, 1), date(2031, 3, 1), c="0")     # no accrued, so dirty = clean
    with pytest.raises(SolverError, match="bracket"):       # needs a yield above the 1000% bracket
        yield_from_price(z, date(2026, 12, 8), D("0.000001"))


def test_yield_undefined_when_no_discount_time_left():
    # 30/360 US: 30-Mar to 31-Mar is 0 days, so price does not depend on yield.
    b = mk(date(2023, 3, 31), date(2024, 3, 31))
    assert cashflow_view(b, date(2024, 3, 30)).w == 0
    price_from_yield(b, date(2024, 3, 30), D("0.05"))           # pricing is still fine
    with pytest.raises(SolverError, match="undefined"):
        yield_from_price(b, date(2024, 3, 30), D(99))


def test_maturity_on_weekend_or_holiday_adjusts_payment_not_accrual():
    hol = Calendar("H", frozenset({date(2028, 8, 15)}))
    b = mk(date(2023, 8, 15), date(2028, 8, 15), f=1, dc=DayCount.ACT_365F, calendar=hol)
    assert b.schedule.payment_dates(hol, BDC.FOLLOWING)[-1] == date(2028, 8, 16)
    assert b.schedule.payment_dates(hol, BDC.PRECEDING)[-1] == date(2028, 8, 14)
    assert b.schedule.coupon_dates[-1] == date(2028, 8, 15)       # pricing date unadjusted


def test_leap_year_act_act_isda_accrual():
    b = mk(date(2023, 7, 1), date(2028, 7, 1), c="0.0732", f=2, dc=DayCount.ACT_ACT_ISDA)
    # 1-Jan-2024 .. 1-Mar-2024 is 60 days in a leap year.
    assert cashflow_view(b, date(2024, 3, 1)).accrued == D("7.32") * D(60) / D(366)


def test_month_end_coupons_31st_to_30_day_month():
    b = mk(date(2025, 3, 31), date(2028, 3, 31), f=4, dc=DayCount.ACT_360)
    assert b.schedule.coupon_dates[:3] == (date(2025, 6, 30), date(2025, 9, 30), date(2025, 12, 31))


def test_frequency_not_dividing_tenor_gives_stub():
    b = mk(date(2025, 5, 10), date(2030, 2, 20), dc=DayCount.ACT_365F)
    assert not b.schedule.regular_first_period
    assert b.schedule.first_coupon_date == date(2025, 8, 20)


def test_very_long_tenor_monthly():
    b = mk(date(2000, 1, 31), date(2100, 1, 31), c="0.04", f=12, dc=DayCount.ACT_ACT_ISDA)
    s = date(2026, 12, 8)
    a = analytics(b, s, ytm=D("0.045"))
    assert cashflow_view(b, s).periods_remaining == 878
    fast = price_batch(BondBatch.from_bonds([b], [s]), 0.045)
    assert abs(float(a.dirty) - fast["dirty"][0]) < 1e-9


def test_zero_coupon_has_no_accrued():
    b = mk(date(2020, 1, 1), date(2030, 1, 1), c="0")
    assert cashflow_view(b, date(2026, 12, 8)).accrued == 0


# ----------------------------------------------------------------- validation (D12)

BASE = {"id": "V", "issue_date": "2024-01-15", "maturity_date": "2030-01-15", "coupon_rate": "0.05",
        "frequency": "2", "day_count": "ACT/360", "settlement_date": "2026-12-08", "yield": "0.05"}


@pytest.mark.parametrize("change, match", [
    ({"coupon_rate": "5"}, "decimals"),
    ({"coupon_rate": "-0.01"}, ">= 0"),
    ({"coupon_rate": "abc"}, "not a number"),
    ({"coupon_rate": "nan"}, "finite"),
    ({"frequency": "3"}, "frequency"),
    ({"frequency": "2.5"}, "integer"),
    ({"maturity_date": "2023-01-15"}, "after issue"),
    ({"face_value": "0"}, "face_value"),
    ({"day_count": "ACT/364"}, "unknown day count"),
    ({"settlement_date": "2031-01-01"}, "on/after maturity"),
    ({"settlement_date": "2023-01-01"}, "before issue"),
    ({"settlement_date": "08/12/2026"}, "ISO date"),
    ({"yield": "-2"}, "-frequency"),
    ({"yield": None, "clean_price": "-5"}, "> 0"),
    ({"clean_price": "99"}, "exactly one"),
    ({"yield": None}, "exactly one"),
    ({"trade_date": "2026-12-04"}, "not both"),
    ({"preset": "XX_CORP"}, "unknown preset"),
    ({"calendar": "NOPE"}, "not found"),
    ({"business_day_convention": "nearest"}, "business-day"),
    ({"stub": "middle"}, "stub"),
])
def test_invalid_records_raise(change, match):
    rec = {**BASE, **change}
    with pytest.raises(BondValidationError, match=match):
        request_from_record(rec, holiday_dir=HOLIDAYS)


def test_preset_fills_conventions_and_explicit_overrides():
    rec = {k: v for k, v in BASE.items() if k not in ("frequency", "day_count")}
    r = request_from_record({**rec, "preset": "US_CORP"})
    assert r.bond.day_count is US and r.bond.frequency == 2
    r = request_from_record({**rec, "preset": "US_CORP", "frequency": "4"})
    assert r.bond.frequency == 4


def test_trade_date_settlement_lag():
    rec = {k: v for k, v in BASE.items() if k != "settlement_date"}
    r = request_from_record({**rec, "trade_date": "2026-12-04", "settlement_days": "2"})   # Friday
    assert r.settlement == date(2026, 12, 8)
    assert WEEKENDS.is_business_day(r.settlement)
