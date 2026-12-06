"""Day-count conventions.

Every function returns exact rationals (int day counts, ``fractions.Fraction`` year
fractions) so the Decimal reference path never rounds. The vectorized path has its
own NumPy implementation of the same rules, checked against this one by parity tests.

Definitions follow the 2006 ISDA definitions (section 4.16) except 30/360 US, which
follows the SIA "30U/360" rule set including the end-of-February adjustments.
"""

from __future__ import annotations

import calendar as _cal
from datetime import date
from enum import Enum
from fractions import Fraction


class DayCount(str, Enum):
    THIRTY_360_US = "30/360 US"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT ISDA"

    @classmethod
    def parse(cls, text: str) -> "DayCount":
        key = " ".join(str(text).upper().replace("_", " ").split())
        try:
            return _ALIASES[key]
        except KeyError:
            valid = ", ".join(sorted(_ALIASES))
            raise ValueError(f"unknown day count {text!r}; accepted: {valid}") from None


# Accepted spellings. Bare "ACT/ACT" maps to ISDA because it is the only ACT/ACT
# variant implemented; this is stated in the README (ICMA is a stretch item).
_ALIASES = {
    "30/360 US": DayCount.THIRTY_360_US, "30/360": DayCount.THIRTY_360_US,
    "30U/360": DayCount.THIRTY_360_US, "BOND BASIS": DayCount.THIRTY_360_US,
    "30E/360": DayCount.THIRTY_E_360, "EUROBOND": DayCount.THIRTY_E_360,
    "EUROBOND BASIS": DayCount.THIRTY_E_360,
    "ACT/360": DayCount.ACT_360, "A/360": DayCount.ACT_360,
    "ACT/365F": DayCount.ACT_365F, "ACT/365": DayCount.ACT_365F,
    "ACT/365 FIXED": DayCount.ACT_365F, "A/365F": DayCount.ACT_365F,
    "ACT/ACT ISDA": DayCount.ACT_ACT_ISDA, "ACT/ACT": DayCount.ACT_ACT_ISDA,
    "A/A ISDA": DayCount.ACT_ACT_ISDA,
}

THIRTY_360_FAMILY = (DayCount.THIRTY_360_US, DayCount.THIRTY_E_360)


def is_last_day_of_feb(d: date) -> bool:
    return d.month == 2 and d.day == _cal.monthrange(d.year, 2)[1]


def _days_30_360(d1: date, d2: date, dc: DayCount) -> int:
    y1, m1, dd1 = d1.year, d1.month, d1.day
    y2, m2, dd2 = d2.year, d2.month, d2.day
    if dc is DayCount.THIRTY_360_US:
        # SIA 30U/360, rules applied in this order:
        # 1) both dates last day of Feb -> D2 = 30
        # 2) D1 last day of Feb        -> D1 = 30
        # 3) D2 = 31 and D1 in (30,31) -> D2 = 30
        # 4) D1 = 31                   -> D1 = 30
        if is_last_day_of_feb(d1) and is_last_day_of_feb(d2):
            dd2 = 30
        if is_last_day_of_feb(d1):
            dd1 = 30
        if dd2 == 31 and dd1 >= 30:
            dd2 = 30
        if dd1 == 31:
            dd1 = 30
    else:  # 30E/360: any 31st becomes 30th, no February rule.
        if dd1 == 31:
            dd1 = 30
        if dd2 == 31:
            dd2 = 30
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (dd2 - dd1)


def day_count_days(start: date, end: date, dc: DayCount) -> int:
    """Day numerator of the convention: 30/360-style days, or actual calendar days."""
    if end < start:
        raise ValueError(f"day count needs start <= end, got {start} > {end}")
    if dc in THIRTY_360_FAMILY:
        return _days_30_360(start, end, dc)
    return (end - start).days


def _year_length(year: int) -> int:
    return 366 if _cal.isleap(year) else 365


def year_fraction(start: date, end: date, dc: DayCount) -> Fraction:
    """Exact year fraction between two dates (start <= end)."""
    if end < start:
        raise ValueError(f"year fraction needs start <= end, got {start} > {end}")
    if dc in THIRTY_360_FAMILY:
        return Fraction(_days_30_360(start, end, dc), 360)
    if dc is DayCount.ACT_360:
        return Fraction((end - start).days, 360)
    if dc is DayCount.ACT_365F:
        return Fraction((end - start).days, 365)
    if dc is DayCount.ACT_ACT_ISDA:
        # Days falling in a leap year count /366, others /365.
        if start.year == end.year:
            return Fraction((end - start).days, _year_length(start.year))
        first = Fraction((date(start.year + 1, 1, 1) - start).days, _year_length(start.year))
        last = Fraction((end - date(end.year, 1, 1)).days, _year_length(end.year))
        return first + (end.year - start.year - 1) + last
    raise ValueError(f"unsupported day count {dc!r}")
