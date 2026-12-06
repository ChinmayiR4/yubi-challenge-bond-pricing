"""Day-count tests. Expected values are worked by hand from the convention rules."""

import random
from datetime import date, timedelta
from fractions import Fraction

import pytest

from bondengine.daycount import DayCount, day_count_days, year_fraction

US, EU = DayCount.THIRTY_360_US, DayCount.THIRTY_E_360
A360, A365, ISDA = DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA


@pytest.mark.parametrize("d1, d2, us_days, eu_days", [
    # 31st -> 31st: both conventions cap both ends at 30.
    (date(2024, 1, 31), date(2024, 3, 31), 60, 60),
    # D1 = 28 Feb in a leap year is NOT the last day of Feb; US keeps D2 = 31.
    (date(2024, 2, 28), date(2024, 3, 31), 33, 32),
    # D1 = last day of Feb (non-leap): US treats it as the 30th, EU does not.
    (date(2023, 2, 28), date(2023, 8, 31), 180, 182),
    # Leap-year end of Feb to end of Aug.
    (date(2024, 2, 29), date(2024, 8, 31), 180, 181),
    # Both last day of Feb: US rule 1 sets D2 = 30 as well.
    (date(2023, 2, 28), date(2024, 2, 29), 360, 361),
    # Ordinary mid-month dates are identical in both.
    (date(2024, 1, 15), date(2024, 7, 15), 180, 180),
    # D2 = 31 with D1 < 30: US leaves D2 alone, EU caps it.
    (date(2024, 1, 15), date(2024, 3, 31), 76, 75),
])
def test_thirty_360_hand_worked(d1, d2, us_days, eu_days):
    assert day_count_days(d1, d2, US) == us_days
    assert day_count_days(d1, d2, EU) == eu_days
    assert year_fraction(d1, d2, US) == Fraction(us_days, 360)
    assert year_fraction(d1, d2, EU) == Fraction(eu_days, 360)


def test_actual_conventions():
    d1, d2 = date(2024, 1, 1), date(2024, 7, 1)   # 31+29+31+30+31+30 = 182 days
    assert day_count_days(d1, d2, A360) == 182
    assert year_fraction(d1, d2, A360) == Fraction(182, 360)
    assert year_fraction(d1, d2, A365) == Fraction(182, 365)
    assert year_fraction(d1, d2, ISDA) == Fraction(182, 366)


def test_act_act_isda_across_year_end():
    # 2023 part: 1-Nov-2023 .. 1-Jan-2024 = 61 days / 365; 2024 part: 31+29+31+30 = 121 / 366.
    assert year_fraction(date(2023, 11, 1), date(2024, 5, 1), ISDA) == Fraction(61, 365) + Fraction(121, 366)


def test_act_act_isda_multi_year():
    # 306/366 (rest of 2020) + 2 full years + 59/365 (Jan+Feb 2023)
    expected = Fraction(306, 366) + 2 + Fraction(59, 365)
    assert year_fraction(date(2020, 3, 1), date(2023, 3, 1), ISDA) == expected
    assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), ISDA) == 1


def test_same_day_is_zero():
    d = date(2025, 6, 30)
    for dc in DayCount:
        assert year_fraction(d, d, dc) == 0


def test_reversed_dates_rejected():
    with pytest.raises(ValueError):
        year_fraction(date(2025, 1, 2), date(2025, 1, 1), A360)
    with pytest.raises(ValueError):
        day_count_days(date(2025, 1, 2), date(2025, 1, 1), US)


def test_parse_aliases_and_rejects_unknown():
    assert DayCount.parse("30/360") is US
    assert DayCount.parse("act/365") is A365
    assert DayCount.parse("ACT/ACT") is ISDA
    assert DayCount.parse(" 30e/360 ") is EU
    with pytest.raises(ValueError, match="unknown day count"):
        DayCount.parse("ACT/364")


def _random_dates(rng, n):
    base = date(1999, 1, 1)
    for _ in range(n):
        a = base + timedelta(days=rng.randrange(0, 365 * 40))
        b = a + timedelta(days=rng.randrange(0, 2000))
        c = b + timedelta(days=rng.randrange(0, 2000))
        yield a, b, c


def test_non_negative_and_monotone_in_end_date():
    rng = random.Random(7)
    for a, b, c in _random_dates(rng, 3000):
        for dc in DayCount:
            fb, fc = year_fraction(a, b, dc), year_fraction(a, c, dc)
            assert fb >= 0 and fc >= fb


@pytest.mark.parametrize("dc", [A360, A365, ISDA])
def test_actual_conventions_are_additive(dc):
    rng = random.Random(11)
    for a, b, c in _random_dates(rng, 3000):
        assert year_fraction(a, b, dc) + year_fraction(b, c, dc) == year_fraction(a, c, dc)


def test_thirty_360_additive_away_from_month_ends():
    # 30/360 is additive when no date is a 31st or end of February.
    rng = random.Random(3)
    for _ in range(2000):
        dates = sorted(date(rng.randrange(2000, 2040), rng.randrange(1, 13), rng.randrange(1, 28))
                       for _ in range(3))
        a, b, c = dates
        for dc in (US, EU):
            assert year_fraction(a, b, dc) + year_fraction(b, c, dc) == year_fraction(a, c, dc)
