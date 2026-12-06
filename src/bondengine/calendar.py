"""Business-day calendars and adjustment conventions.

A calendar is weekends (Saturday, Sunday) plus an optional holiday set loaded from a
text file (one ISO date per line, '#' comments). No third-party calendar library: the
holiday list is data, testable and replaceable (decision D9).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum
from pathlib import Path


class BusinessDayConvention(str, Enum):
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    UNADJUSTED = "UNADJUSTED"

    @classmethod
    def parse(cls, text: str) -> "BusinessDayConvention":
        key = str(text).strip().upper().replace(" ", "_").replace("-", "_")
        aliases = {"F": "FOLLOWING", "MF": "MODIFIED_FOLLOWING", "MODFOLLOWING": "MODIFIED_FOLLOWING",
                   "P": "PRECEDING", "NONE": "UNADJUSTED", "U": "UNADJUSTED"}
        key = aliases.get(key, key)
        try:
            return cls(key)
        except ValueError:
            valid = ", ".join(m.value for m in cls)
            raise ValueError(f"unknown business-day convention {text!r}; accepted: {valid}") from None


_ONE_DAY = timedelta(days=1)


@dataclass(frozen=True)
class Calendar:
    name: str = "WEEKENDS"
    holidays: frozenset[date] = field(default_factory=frozenset)

    def is_business_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self.holidays

    def adjust(self, d: date, bdc: BusinessDayConvention) -> date:
        if bdc is BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d
        if bdc is BusinessDayConvention.FOLLOWING:
            return self._roll(d, +1)
        if bdc is BusinessDayConvention.PRECEDING:
            return self._roll(d, -1)
        if bdc is BusinessDayConvention.MODIFIED_FOLLOWING:
            nxt = self._roll(d, +1)
            # Rolling forward must not leave the month; if it does, roll back instead.
            return nxt if nxt.month == d.month else self._roll(d, -1)
        raise ValueError(f"unsupported business-day convention {bdc!r}")

    def add_business_days(self, d: date, n: int) -> date:
        """Roll d forward to a business day, then step n business days forward."""
        if n < 0:
            raise ValueError("business-day offset must be >= 0")
        d = self._roll(d, +1) if not self.is_business_day(d) else d
        for _ in range(n):
            d = self._roll(d + _ONE_DAY, +1)
        return d

    def _roll(self, d: date, step: int) -> date:
        delta = _ONE_DAY if step > 0 else -_ONE_DAY
        while not self.is_business_day(d):
            d += delta
        return d


WEEKENDS = Calendar()


def load_calendar(path: str | Path, name: str | None = None) -> Calendar:
    path = Path(path)
    holidays: set[date] = set()
    for lineno, raw in enumerate(path.read_text().splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        try:
            holidays.add(date.fromisoformat(line))
        except ValueError:
            raise ValueError(f"{path}:{lineno}: not an ISO date: {line!r}") from None
    return Calendar(name=name or path.stem, holidays=frozenset(holidays))


def resolve_calendar(name: str | None, holiday_dir: str | Path | None = None) -> Calendar:
    """'WEEKENDS' (or empty) gives the weekend-only calendar; any other name loads
    <holiday_dir>/<name>.txt."""
    if not name or str(name).strip().upper() == "WEEKENDS":
        return WEEKENDS
    if holiday_dir is None:
        raise ValueError(f"calendar {name!r} requested but no holiday directory configured")
    path = Path(holiday_dir) / f"{name}.txt"
    if not path.exists():
        raise ValueError(f"calendar {name!r} not found (expected file {path})")
    return load_calendar(path, name)


def settlement_date(trade_date: date, settlement_days: int, cal: Calendar = WEEKENDS) -> date:
    """T+n settlement: trade date rolled to a business day, then n business days later."""
    if settlement_days not in (0, 1, 2, 3):
        raise ValueError(f"settlement_days must be 0..3 (T+0..T+3), got {settlement_days}")
    return cal.add_business_days(trade_date, settlement_days)
