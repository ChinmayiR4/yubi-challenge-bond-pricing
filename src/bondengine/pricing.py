"""Reference pricing path: price <-> yield and accrued interest.

All date arithmetic is exact (``Fraction``); the money arithmetic runs on a chosen
number type. With ``num=Decimal`` (the default) every operation uses a 50-digit
context, which makes this the exactness oracle the vectorized path is tested against.
With ``num=float`` the same algorithm is the naive scalar baseline for benchmarks.

Formulation (face = 100, f coupons per year, v = 1 / (1 + y/f)):
  Settlement s lies in quasi-coupon period [q_prev, q_next) of the backward grid.
  w = days(s, q_next) / days(q_prev, q_next), with 30/360 days for the 30/360 family
      and actual days otherwise (street convention).
  Remaining grid dates g_0 = q_next, ..., g_{n-1} = maturity have exponents w + j.
  Dirty = sum_j CF_j * v^(w + j)                         if n >= 2
        = CF_last / (1 + w * y / f)                      if n == 1 (simple interest, D6)
  CF_j  = regular coupon 100*c/f, the stub coupon 100*c*DCF(issue, first coupon) for an
          irregular first period, 0 on quasi dates inside a long stub, +100 at maturity.
  Accrued = 100 * c * DCF(accrual start, s), accrual start = last coupon date or issue.
  Clean = Dirty - Accrued.
Pricing uses unadjusted schedule dates (street convention; SEBI's RFQ yield-to-price
computation also uses unadjusted due dates). Business-day adjustment applies to
settlement and to reported payment dates.
"""

from __future__ import annotations

import decimal
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from fractions import Fraction
from typing import Callable

from .bond import Bond, BondValidationError, SolverError
from .daycount import THIRTY_360_FAMILY, day_count_days, year_fraction
from .solver import SolveResult, newton_then_brent

REFERENCE_PRECISION = 50
YIELD_BRACKET = ("-0.99", "10")          # D8 bracket for the Brent fallback


def _ctx() -> decimal.Context:
    return decimal.Context(prec=REFERENCE_PRECISION, rounding=decimal.ROUND_HALF_EVEN)


@dataclass(frozen=True)
class CashflowView:
    """Exact, yield-independent description of a bond's remaining cash flows at settlement."""
    settlement: date
    w: Fraction                              # fraction of the current quasi period still to run
    periods_remaining: int                   # n: grid dates after settlement, maturity included
    flows: tuple[tuple[int, Fraction], ...]  # (j, amount) for non-zero cash flows, exponent w + j
    accrued: Fraction
    accrual_start: date
    next_coupon: date


def _period_days(start: date, end: date, bond: Bond) -> int:
    if bond.day_count in THIRTY_360_FAMILY:
        return day_count_days(start, end, bond.day_count)
    return (end - start).days


def coupon_amount(bond: Bond, coupon_date: date) -> Fraction:
    """Coupon per 100 face paid on a scheduled coupon date."""
    c = Fraction(bond.coupon_rate)
    sched = bond.schedule
    if coupon_date == sched.first_coupon_date and not sched.regular_first_period:
        return 100 * c * year_fraction(bond.issue_date, coupon_date, bond.day_count)
    return 100 * c / bond.frequency


def accrued_interest_exact(bond: Bond, settlement: date) -> Fraction:
    start = bond.schedule.previous_coupon_or_issue(settlement)
    return 100 * Fraction(bond.coupon_rate) * year_fraction(start, settlement, bond.day_count)


def cashflow_view(bond: Bond, settlement: date) -> CashflowView:
    bond.check_settlement(settlement)
    sched = bond.schedule
    i = sched.locate(settlement)
    q_prev, q_next = sched.grid[i], sched.grid[i + 1]
    period = _period_days(q_prev, q_next, bond)
    w = Fraction(_period_days(settlement, q_next, bond), period)
    coupons = set(sched.coupon_dates)
    flows = []
    remaining = sched.grid[i + 1:]
    for j, g in enumerate(remaining):
        amount = coupon_amount(bond, g) if g in coupons else Fraction(0)
        if g == bond.maturity_date:
            amount += 100
        if amount:
            flows.append((j, amount))
    start = sched.previous_coupon_or_issue(settlement)
    accrued = 100 * Fraction(bond.coupon_rate) * year_fraction(start, settlement, bond.day_count)
    next_cpn = next(d for d in sched.coupon_dates if d > settlement)
    return CashflowView(settlement, w, len(remaining), tuple(flows), accrued, start, next_cpn)


# ------------------------------------------------------------------ valuation core

def _to(num: Callable, fr: Fraction):
    return num(fr.numerator) / num(fr.denominator)


def dirty_and_derivatives(view: CashflowView, y, f: int, num: Callable = Decimal, order: int = 2):
    """Return (P, dP/dy, d2P/dy2, sum t*PV) at yield y (y already of type num).

    order=0 skips the derivatives (returns zeros for them)."""
    w = _to(num, view.w)
    fy = y / f
    zero = num(0)
    if view.periods_remaining == 1:
        # Final period: simple-interest discounting (D6).
        (_, amount), = view.flows
        a = _to(num, amount)
        denom = 1 + w * fy
        if denom <= 0:
            raise BondValidationError(f"yield {y} makes 1 + w*y/f <= 0 in the final period")
        p = a / denom
        if order == 0:
            return p, zero, zero, zero
        tau = w / f                                    # time to the cash flow, in years
        return p, -a * tau / (denom * denom), 2 * a * tau * tau / (denom * denom * denom), tau * p

    base = 1 + fy
    if base <= 0:
        raise BondValidationError(f"yield {y} <= -frequency; discount factor undefined")
    v = 1 / base
    df0 = base ** -w if w != 0 else num(1)            # v^w
    p = d1 = d2 = tsum = zero
    last_j, df = 0, df0
    for j, amount in view.flows:
        for _ in range(j - last_j):                    # advance v^(w + j) one period at a time
            df = df * v
        last_j = j
        pv = _to(num, amount) * df
        e = w + j                                      # exponent, in periods
        p += pv
        if order:
            tsum += e * pv
            d2 += e * (e + 1) * pv
    if order == 0:
        return p, zero, zero, zero
    d1 = -tsum * v / f                                 # dP/dy = -sum(e*PV) / (f * (1+y/f))
    d2 = d2 * v * v / (f * f)
    return p, d1, d2, tsum / f


# ------------------------------------------------------------------ public API

@dataclass(frozen=True)
class PriceResult:
    dirty: Decimal
    clean: Decimal
    accrued: Decimal
    ytm: Decimal


def price_from_yield(bond: Bond, settlement: date, ytm, num: Callable = Decimal) -> PriceResult:
    with decimal.localcontext(_ctx()):
        view = cashflow_view(bond, settlement)
        y = to_num(ytm, num)
        dirty, *_ = dirty_and_derivatives(view, y, bond.frequency, num, order=0)
        ai = _to(num, view.accrued)
        return PriceResult(dirty=dirty, clean=dirty - ai, accrued=ai, ytm=y)


def to_num(x, num: Callable):
    """Convert an input to the working number type; floats go to Decimal via their
    shortest repr so 0.05 becomes Decimal('0.05'), not its binary expansion."""
    if num is Decimal and isinstance(x, float):
        return Decimal(repr(x))
    return num(x)


def accrued_interest(bond: Bond, settlement: date, num: Callable = Decimal):
    bond.check_settlement(settlement)
    with decimal.localcontext(_ctx()):
        return _to(num, accrued_interest_exact(bond, settlement))


def yield_from_price(bond: Bond, settlement: date, clean_price, num: Callable = Decimal,
                     return_details: bool = False):
    """Yield (compounded f times a year) that reproduces the given clean price."""
    with decimal.localcontext(_ctx()):
        view = cashflow_view(bond, settlement)
        if view.periods_remaining == 1 and view.w == 0:
            # e.g. 30/360 settle on the 30th, maturity on the 31st: zero discount time,
            # so every yield gives the same price and the yield is not identifiable.
            raise SolverError(f"bond {bond.bond_id!r}: yield undefined at {settlement}: zero day-count "
                              "time to the final cash flow, price does not depend on yield")
        target = num(clean_price) + _to(num, view.accrued)
        if target <= 0:
            raise BondValidationError(f"dirty price implied by clean {clean_price} is not positive")
        f = bond.frequency

        def g(y):
            p, d1, _, _ = dirty_and_derivatives(view, y, f, num, order=1)
            return p - target, d1

        if num is Decimal:
            xtol, eps = Decimal("1e-30"), Decimal("1e-48")
        else:
            xtol, eps = 1e-15, 2.220446049250313e-16
        lo, hi = num(YIELD_BRACKET[0]), num(YIELD_BRACKET[1])
        # Duration-based start: begin at the coupon rate (5% for zeros); the first Newton
        # step from there is exactly dy = dP / (ModDur * P).
        y0 = num(str(bond.coupon_rate)) if bond.coupon_rate > 0 else num("0.05")
        res: SolveResult = newton_then_brent(g, y0, lo, hi, xtol, eps)
        return res if return_details else res.root
