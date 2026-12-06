import random
from datetime import date

import pytest

from bondengine.calendar import WEEKENDS, BusinessDayConvention as BDC
from bondengine.schedule import StubType, add_months, generate_schedule


def test_regular_semiannual():
    s = generate_schedule(date(2024, 3, 15), date(2029, 3, 15), 2)
    assert s.regular_first_period
    assert len(s.coupon_dates) == 10
    assert s.coupon_dates[0] == date(2024, 9, 15)
    assert s.grid[0] == date(2024, 3, 15)


def test_end_of_month_rule():
    s = generate_schedule(date(2025, 3, 31), date(2027, 3, 31), 2)
    assert s.coupon_dates == (date(2025, 9, 30), date(2026, 3, 31), date(2026, 9, 30), date(2027, 3, 31))


def test_eom_off_keeps_day_without_drift():
    # 30-Jun maturity is month end; with eom=False the 30th is kept (not rolled to the 31st).
    s = generate_schedule(date(2025, 6, 30), date(2027, 6, 30), 2, eom=False)
    assert s.coupon_dates == (date(2025, 12, 30), date(2026, 6, 30), date(2026, 12, 30), date(2027, 6, 30))
    s = generate_schedule(date(2025, 6, 30), date(2027, 6, 30), 2, eom=True)
    assert s.coupon_dates[0] == date(2025, 12, 31)


def test_february_maturities():
    s = generate_schedule(date(2026, 2, 28), date(2028, 2, 29), 2)   # leap-year maturity, month end
    assert s.coupon_dates == (date(2026, 8, 31), date(2027, 2, 28), date(2027, 8, 31), date(2028, 2, 29))


def test_monthly_31st():
    s = generate_schedule(date(2024, 10, 31), date(2025, 1, 31), 12)
    assert s.coupon_dates == (date(2024, 11, 30), date(2024, 12, 31), date(2025, 1, 31))


def test_short_and_long_first_stub():
    issue, mat = date(2024, 1, 15), date(2029, 4, 15)
    short = generate_schedule(issue, mat, 2, StubType.SHORT)
    assert not short.regular_first_period
    assert short.grid[0] == date(2023, 10, 15)
    assert short.coupon_dates[0] == date(2024, 4, 15)
    assert len(short.coupon_dates) == 11
    long_ = generate_schedule(issue, mat, 2, StubType.LONG)
    assert long_.coupon_dates[0] == date(2024, 10, 15)
    assert len(long_.coupon_dates) == 10
    assert long_.grid == short.grid          # same quasi-coupon grid, fewer payments


def test_one_period_bond_with_stub_keeps_its_only_coupon():
    s = generate_schedule(date(2025, 2, 1), date(2025, 6, 15), 2, StubType.LONG)
    assert s.coupon_dates == (date(2025, 6, 15),)


def test_locate_and_previous_coupon():
    s = generate_schedule(date(2024, 1, 15), date(2029, 4, 15), 2)
    assert s.grid[s.locate(date(2024, 2, 1))] == date(2023, 10, 15)
    assert s.previous_coupon_or_issue(date(2024, 2, 1)) == date(2024, 1, 15)   # in stub: issue
    assert s.grid[s.locate(date(2024, 4, 15))] == date(2024, 4, 15)          # on a coupon date
    assert s.previous_coupon_or_issue(date(2024, 4, 15)) == date(2024, 4, 15)
    with pytest.raises(ValueError):
        s.locate(date(2029, 4, 15))      # settlement on maturity
    with pytest.raises(ValueError):
        s.locate(date(2024, 1, 14))      # before issue


def test_payment_dates_adjusted():
    s = generate_schedule(date(2025, 5, 31), date(2026, 5, 31), 2)   # 31-May-2026 is a Sunday
    assert s.coupon_dates[-1] == date(2026, 5, 31)
    assert s.payment_dates(WEEKENDS, BDC.MODIFIED_FOLLOWING)[-1] == date(2026, 5, 29)
    assert s.payment_dates(WEEKENDS, BDC.FOLLOWING)[-1] == date(2026, 6, 1)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        generate_schedule(date(2025, 1, 1), date(2026, 1, 1), 3)
    with pytest.raises(ValueError):
        generate_schedule(date(2025, 1, 1), date(2025, 1, 1), 2)


def test_schedule_integrity_random():
    """Invariant 7: strictly increasing, ends at maturity, count matches tenor."""
    rng = random.Random(42)
    for _ in range(3000):
        f = rng.choice((1, 2, 4, 12))
        step = 12 // f
        issue = date(rng.randrange(2000, 2030), rng.randrange(1, 13), rng.randrange(1, 29))
        maturity = add_months(issue, rng.randrange(1, 360), False)
        maturity = maturity.replace(day=rng.randrange(1, 29))
        if maturity <= issue:
            continue
        stub = rng.choice(list(StubType))
        s = generate_schedule(issue, maturity, f, stub)
        assert all(a < b for a, b in zip(s.grid, s.grid[1:]))
        assert all(a < b for a, b in zip(s.coupon_dates, s.coupon_dates[1:]))
        assert s.grid[-1] == s.coupon_dates[-1] == maturity
        assert s.grid[0] <= issue < s.grid[1]
        assert set(s.coupon_dates) <= set(s.grid)
        if s.regular_first_period:
            months = (maturity.year - issue.year) * 12 + maturity.month - issue.month
            assert len(s.coupon_dates) == months // step
