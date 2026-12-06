"""Bond definition, validation and the single input schema shared by CSV and JSON.

Invalid input raises a typed exception (decision D12); nothing is clamped or guessed.
Every bond declares its day count and frequency, either directly or through a named
preset (decision D5).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from functools import cached_property
from pathlib import Path
from typing import Any, Mapping

from .calendar import WEEKENDS, BusinessDayConvention, Calendar, resolve_calendar, settlement_date
from .daycount import DayCount
from .schedule import VALID_FREQUENCIES, Schedule, StubType, generate_schedule


class BondEngineError(Exception):
    """Base class for all engine errors."""


class BondValidationError(BondEngineError, ValueError):
    """The term sheet or pricing request is inconsistent or incomplete."""


class SettlementError(BondEngineError, ValueError):
    """Settlement date is outside the bond's life."""


class SolverError(BondEngineError, ArithmeticError):
    """No yield reproduces the requested price."""


# Market presets (provisional until reference data confirms them).
#   US_CORP: SIFMA corporate convention, 30/360, semi-annual, T+1 since May 2024.
#   IN_CORP: SEBI listed corporate debt, Actual/Actual, annual coupons, T+1.
#            SEBI: coupon on a holiday is paid the following working day.
PRESETS: dict[str, dict[str, Any]] = {
    "US_CORP": {"day_count": "30/360 US", "frequency": 2,
                "business_day_convention": "FOLLOWING", "settlement_days": 1},
    "IN_CORP": {"day_count": "ACT/ACT ISDA", "frequency": 1,
                "business_day_convention": "FOLLOWING", "settlement_days": 1},
}

MAX_COUPON_RATE = Decimal(1)   # 100%: anything above is almost certainly a percent-vs-decimal slip


@dataclass(frozen=True)
class Bond:
    bond_id: str
    issue_date: date
    maturity_date: date
    coupon_rate: Decimal            # annual, as a decimal fraction: 0.0725 means 7.25%
    frequency: int                  # coupons (or compounding periods for zeros) per year
    day_count: DayCount
    business_day_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    stub: StubType = StubType.SHORT
    eom: bool = True
    calendar: Calendar = field(default=WEEKENDS, compare=False)
    face_value: Decimal = Decimal(100)

    def __post_init__(self) -> None:
        def fail(msg: str) -> None:
            raise BondValidationError(f"bond {self.bond_id!r}: {msg}")

        if not isinstance(self.issue_date, date) or not isinstance(self.maturity_date, date):
            fail("issue_date and maturity_date must be dates")
        if self.maturity_date <= self.issue_date:
            fail(f"maturity {self.maturity_date} must be after issue {self.issue_date}")
        if not isinstance(self.coupon_rate, Decimal) or not self.coupon_rate.is_finite():
            fail(f"coupon_rate must be a finite Decimal, got {self.coupon_rate!r}")
        if self.coupon_rate < 0:
            fail(f"coupon_rate must be >= 0, got {self.coupon_rate}")
        if self.coupon_rate > MAX_COUPON_RATE:
            fail(f"coupon_rate {self.coupon_rate} > 1; give rates as decimals (0.0725 for 7.25%)")
        if self.frequency not in VALID_FREQUENCIES:
            fail(f"frequency must be one of {VALID_FREQUENCIES}, got {self.frequency}")
        if not isinstance(self.face_value, Decimal) or not self.face_value.is_finite() or self.face_value <= 0:
            fail(f"face_value must be a positive finite Decimal, got {self.face_value!r}")
        for name, typ in (("day_count", DayCount), ("business_day_convention", BusinessDayConvention),
                          ("stub", StubType)):
            if not isinstance(getattr(self, name), typ):
                fail(f"{name} must be a {typ.__name__}")

    @cached_property
    def schedule(self) -> Schedule:
        return generate_schedule(self.issue_date, self.maturity_date, self.frequency, self.stub, self.eom)

    @property
    def is_zero_coupon(self) -> bool:
        return self.coupon_rate == 0

    def check_settlement(self, settlement: date) -> None:
        if settlement < self.issue_date:
            raise SettlementError(f"bond {self.bond_id!r}: settlement {settlement} before issue {self.issue_date}")
        if settlement >= self.maturity_date:
            raise SettlementError(
                f"bond {self.bond_id!r}: settlement {settlement} on/after maturity {self.maturity_date}")


@dataclass(frozen=True)
class PricingRequest:
    """One input row: a bond, a settlement date, and exactly one of yield or clean price."""
    bond: Bond
    settlement: date
    ytm: Decimal | None = None
    clean_price: Decimal | None = None


# ---------------------------------------------------------------- record parsing

SCHEMA_FIELDS = (
    "id", "preset", "issue_date", "maturity_date", "coupon_rate", "frequency", "day_count",
    "business_day_convention", "stub", "eom", "calendar", "face_value",
    "trade_date", "settlement_days", "settlement_date", "yield", "clean_price",
)


def _blank(v: Any) -> bool:
    return v is None or (isinstance(v, str) and v.strip() == "")


def _dec(name: str, v: Any) -> Decimal:
    if isinstance(v, float):
        v = repr(v)          # shortest round-trip form, so 0.1 stays 0.1
    try:
        d = Decimal(str(v).strip())
    except (InvalidOperation, ValueError):
        raise BondValidationError(f"{name}: not a number: {v!r}") from None
    if not d.is_finite():
        raise BondValidationError(f"{name}: must be finite, got {v!r}")
    return d


def _date(name: str, v: Any) -> date:
    if isinstance(v, date):
        return v
    try:
        return date.fromisoformat(str(v).strip())
    except ValueError:
        raise BondValidationError(f"{name}: not an ISO date (YYYY-MM-DD): {v!r}") from None


def _int(name: str, v: Any) -> int:
    d = _dec(name, v)
    if d != d.to_integral_value():
        raise BondValidationError(f"{name}: must be an integer, got {v!r}")
    return int(d)


def _bool(name: str, v: Any) -> bool:
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "y"):
        return True
    if s in ("0", "false", "no", "n"):
        return False
    raise BondValidationError(f"{name}: not a boolean: {v!r}")


def request_from_record(rec: Mapping[str, Any], holiday_dir: str | Path | None = None) -> PricingRequest:
    """Parse one CSV row / JSON object into a validated PricingRequest."""
    unknown = set(rec) - set(SCHEMA_FIELDS)
    if unknown:
        raise BondValidationError(f"unknown field(s): {sorted(unknown)}; schema: {list(SCHEMA_FIELDS)}")
    r = {k: v for k, v in rec.items() if not _blank(v)}
    bond_id = str(r.get("id", "")).strip()
    if not bond_id:
        raise BondValidationError("id is required")

    if "preset" in r:
        name = str(r["preset"]).strip().upper()
        if name not in PRESETS:
            raise BondValidationError(f"bond {bond_id!r}: unknown preset {name!r}; known: {sorted(PRESETS)}")
        r = {**PRESETS[name], **r}          # explicit fields override the preset

    missing = [k for k in ("issue_date", "maturity_date", "coupon_rate", "frequency", "day_count") if k not in r]
    if missing:
        raise BondValidationError(f"bond {bond_id!r}: missing required field(s) {missing} (or give a preset)")

    try:
        bond = Bond(
            bond_id=bond_id,
            issue_date=_date("issue_date", r["issue_date"]),
            maturity_date=_date("maturity_date", r["maturity_date"]),
            coupon_rate=_dec("coupon_rate", r["coupon_rate"]),
            frequency=_int("frequency", r["frequency"]),
            day_count=DayCount.parse(r["day_count"]),
            business_day_convention=BusinessDayConvention.parse(r.get("business_day_convention", "FOLLOWING")),
            stub=StubType.parse(r.get("stub", "SHORT")),
            eom=_bool("eom", r.get("eom", True)),
            calendar=resolve_calendar(r.get("calendar"), holiday_dir),
            face_value=_dec("face_value", r.get("face_value", 100)),
        )
    except BondValidationError:
        raise
    except ValueError as exc:                      # enum parsing, calendar lookup
        raise BondValidationError(f"bond {bond_id!r}: {exc}") from None

    if "settlement_date" in r:
        if "trade_date" in r:
            raise BondValidationError(f"bond {bond_id!r}: give settlement_date or trade_date, not both")
        settle = _date("settlement_date", r["settlement_date"])
    elif "trade_date" in r:
        days = _int("settlement_days", r.get("settlement_days", 2))
        try:
            settle = settlement_date(_date("trade_date", r["trade_date"]), days, bond.calendar)
        except ValueError as exc:
            raise BondValidationError(f"bond {bond_id!r}: {exc}") from None
    else:
        raise BondValidationError(f"bond {bond_id!r}: settlement_date or trade_date is required")
    bond.check_settlement(settle)

    has_y, has_p = "yield" in r, "clean_price" in r
    if has_y == has_p:
        raise BondValidationError(f"bond {bond_id!r}: give exactly one of yield or clean_price")
    ytm = _dec("yield", r["yield"]) if has_y else None
    price = _dec("clean_price", r["clean_price"]) if has_p else None
    if ytm is not None and ytm <= -bond.frequency:
        raise BondValidationError(f"bond {bond_id!r}: yield {ytm} <= -frequency; discount factor undefined")
    if price is not None and price <= 0:
        raise BondValidationError(f"bond {bond_id!r}: clean_price must be > 0, got {price}")
    return PricingRequest(bond, settle, ytm, price)
