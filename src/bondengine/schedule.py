"""Coupon schedule generation.

Dates are generated backward from maturity in steps of 12/f months. Each date is
computed directly as ``maturity - k * step`` months (never by repeated stepping), so a
31st never drifts to the 28th after passing through February.

End-of-month rule: if ``eom`` is set and maturity is the last day of its month, every
schedule date is the last day of its month (e.g. 31-Mar maturity gives 30-Sep coupons).

The backward grid is extended until it reaches or passes the issue date. Grid points
before the first coupon date are *quasi-coupon dates*: they carry no payment but define
the discounting periods, which is how stub periods are priced (street convention).

Stubs: if the issue date is not on the grid, the first period is irregular.
  short (default): first coupon on the first grid date after issue.
  long:            the short stub is merged into the following period.
"""

from __future__ import annotations

import calendar as _cal
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from enum import Enum

from .calendar import BusinessDayConvention, Calendar

VALID_FREQUENCIES = (1, 2, 4, 12)


class StubType(str, Enum):
    SHORT = "SHORT"
    LONG = "LONG"

    @classmethod
    def parse(cls, text: str) -> "StubType":
        key = str(text).strip().upper()
        aliases = {"SHORT_FIRST": "SHORT", "LONG_FIRST": "LONG"}
        try:
            return cls(aliases.get(key, key))
        except ValueError:
            raise ValueError(f"unknown stub type {text!r}; accepted: SHORT, LONG") from None


def is_month_end(d: date) -> bool:
    return d.day == _cal.monthrange(d.year, d.month)[1]


def add_months(d: date, months: int, roll_to_month_end: bool = False) -> date:
    total = d.year * 12 + (d.month - 1) + months
    year, month = divmod(total, 12)
    month += 1
    dim = _cal.monthrange(year, month)[1]
    day = dim if roll_to_month_end else min(d.day, dim)
    return date(year, month, day)


@dataclass(frozen=True)
class Schedule:
    issue_date: date
    maturity_date: date
    frequency: int
    grid: tuple[date, ...]          # ascending; grid[0] <= issue < grid[1]; grid[-1] = maturity
    coupon_dates: tuple[date, ...]  # unadjusted payment dates, ascending, last = maturity
    regular_first_period: bool      # issue date lies on the grid (no stub)

    @property
    def first_coupon_date(self) -> date:
        return self.coupon_dates[0]

    def locate(self, settlement: date) -> int:
        """Index i with grid[i] <= settlement < grid[i+1]. Requires issue <= settlement < maturity."""
        if not (self.issue_date <= settlement < self.maturity_date):
            raise ValueError(
                f"settlement {settlement} outside [issue {self.issue_date}, maturity {self.maturity_date})")
        return bisect_right(self.grid, settlement) - 1

    def previous_coupon_or_issue(self, settlement: date) -> date:
        """Accrual start for a given settlement: last coupon date on/before it, else issue."""
        idx = bisect_right(self.coupon_dates, settlement) - 1
        return self.coupon_dates[idx] if idx >= 0 else self.issue_date

    def payment_dates(self, cal: Calendar, bdc: BusinessDayConvention) -> tuple[date, ...]:
        return tuple(cal.adjust(d, bdc) for d in self.coupon_dates)


def generate_schedule(issue: date, maturity: date, frequency: int,
                      stub: StubType = StubType.SHORT, eom: bool = True) -> Schedule:
    if frequency not in VALID_FREQUENCIES:
        raise ValueError(f"frequency must be one of {VALID_FREQUENCIES}, got {frequency}")
    if maturity <= issue:
        raise ValueError(f"maturity {maturity} must be after issue {issue}")
    step = 12 // frequency
    roll = eom and is_month_end(maturity)

    backward = [maturity]
    k = 1
    while backward[-1] > issue:
        backward.append(add_months(maturity, -k * step, roll))
        k += 1
    grid = tuple(reversed(backward))            # grid[0] <= issue
    coupons = [d for d in grid if d > issue]
    regular = grid[0] == issue
    if not regular and stub is StubType.LONG and len(coupons) >= 2:
        coupons = coupons[1:]                   # merge the short stub into the next period
    return Schedule(issue, maturity, frequency, grid, tuple(coupons), regular)
