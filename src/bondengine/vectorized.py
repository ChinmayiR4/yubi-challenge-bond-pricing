"""Vectorized float64 batch path (the fast path).

An independent NumPy implementation of the reference formulation in ``pricing.py``:
schedule location, stubs, day counts and accrued interest are computed with array
date arithmetic (no per-bond Python loop), and cash flows are priced in padded
matrices. Bonds are sorted by remaining period count and processed in chunks, so
padding waste stays small and memory is bounded for any batch size.

Parity with the Decimal reference path is enforced by tests/test_parity.py (D3: 1e-9
absolute per 100 face).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Sequence

import numpy as np

from .bond import Bond, BondValidationError, SolverError
from .daycount import DayCount
from .schedule import VALID_FREQUENCIES, StubType

DC_CODES = {dc: i for i, dc in enumerate(DayCount)}   # 0: 30/360 US, 1: 30E/360, 2: ACT/360, 3: ACT/365F, 4: ACT/ACT ISDA
_US, _EU, _A360, _A365, _ISDA = range(5)
CHUNK_ELEMENTS = 1 << 21          # rows * width per chunk (~16 MB per float64 matrix)
YIELD_LO, YIELD_HI = -0.99, 10.0
_EPS = float(np.finfo(np.float64).eps)


# ------------------------------------------------------------------ date helpers (int64 days since 1970-01-01)

def _days(d) -> np.ndarray:
    return np.asarray(d, dtype="datetime64[D]").astype(np.int64)


def _ymd(d: np.ndarray):
    dd = d.astype("datetime64[D]")
    m = dd.astype("datetime64[M]")
    year = m.astype(np.int64) // 12 + 1970
    month = m.astype(np.int64) % 12 + 1
    day = (dd - m.astype("datetime64[D]")).astype(np.int64) + 1
    return year, month, day


def _days_in_month(month_index: np.ndarray) -> np.ndarray:
    m = month_index.astype("datetime64[M]")
    return ((m + np.timedelta64(1, "M")).astype("datetime64[D]") - m.astype("datetime64[D]")).astype(np.int64)


def _is_leap(y):
    return (y % 4 == 0) & ((y % 100 != 0) | (y % 400 == 0))


def _grid_date(mat_month: np.ndarray, mat_day: np.ndarray, roll: np.ndarray, months_back: np.ndarray) -> np.ndarray:
    """maturity - months_back months, end-of-month aware. Returns int64 days."""
    mi = mat_month - months_back
    dim = _days_in_month(mi)
    day = np.where(roll, dim, np.minimum(mat_day, dim))
    first = mi.astype("datetime64[M]").astype("datetime64[D]").astype(np.int64)
    return first + day - 1


def _thirty_360_days(d1: np.ndarray, d2: np.ndarray, us: np.ndarray) -> np.ndarray:
    y1, m1, a = _ymd(d1)
    y2, m2, b = _ymd(d2)
    last_feb1 = (m1 == 2) & (a == _days_in_month((y1 - 1970) * 12 + m1 - 1))
    last_feb2 = (m2 == 2) & (b == _days_in_month((y2 - 1970) * 12 + m2 - 1))
    # US (SIA 30U/360) rules in order; EU (30E/360) caps any 31st.
    b = np.where(us & last_feb1 & last_feb2, 30, b)
    a = np.where(us & last_feb1, 30, a)
    b = np.where(us & (b == 31) & (a >= 30), 30, b)
    b = np.where(~us & (b == 31), 30, b)
    a = np.where(a == 31, 30, a)
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (b - a)


def _year_fraction(d1: np.ndarray, d2: np.ndarray, dc: np.ndarray) -> np.ndarray:
    act = (d2 - d1).astype(np.float64)
    thirty = _thirty_360_days(d1, d2, dc == _US).astype(np.float64) / 360.0
    y1, _, _ = _ymd(d1)
    y2, _, _ = _ymd(d2)
    len1 = np.where(_is_leap(y1), 366.0, 365.0)
    len2 = np.where(_is_leap(y2), 366.0, 365.0)
    jan1_next = _days(((y1 + 1 - 1970).astype("datetime64[Y]")).astype("datetime64[D]"))
    jan1_end = _days(((y2 - 1970).astype("datetime64[Y]")).astype("datetime64[D]"))
    isda = np.where(y1 == y2, act / len1,
                    (jan1_next - d1) / len1 + (y2 - y1 - 1) + (d2 - jan1_end) / len2)
    return np.select([dc <= _EU, dc == _A360, dc == _A365], [thirty, act / 360.0, act / 365.0], isda)


def _period_days(d1, d2, dc) -> np.ndarray:
    return np.where(dc <= _EU, _thirty_360_days(d1, d2, dc == _US), d2 - d1)


# ------------------------------------------------------------------ batch container

@dataclass
class BondBatch:
    issue: np.ndarray          # int64 days
    maturity: np.ndarray
    settlement: np.ndarray
    coupon: np.ndarray         # float64 annual rate, decimal
    frequency: np.ndarray      # int64
    day_count: np.ndarray      # int64 code, see DC_CODES
    long_stub: np.ndarray      # bool
    eom: np.ndarray            # bool

    def __len__(self) -> int:
        return len(self.coupon)

    @classmethod
    def from_bonds(cls, bonds: Sequence[Bond], settlements: Sequence[date]) -> "BondBatch":
        return cls(
            issue=_days([b.issue_date for b in bonds]),
            maturity=_days([b.maturity_date for b in bonds]),
            settlement=_days(list(settlements)),
            coupon=np.array([float(b.coupon_rate) for b in bonds], dtype=np.float64),
            frequency=np.array([b.frequency for b in bonds], dtype=np.int64),
            day_count=np.array([DC_CODES[b.day_count] for b in bonds], dtype=np.int64),
            long_stub=np.array([b.stub is StubType.LONG for b in bonds], dtype=bool),
            eom=np.array([b.eom for b in bonds], dtype=bool),
        )

    def validate(self) -> None:
        def check(bad: np.ndarray, msg: str) -> None:
            if bad.any():
                idx = np.flatnonzero(bad)
                raise BondValidationError(f"{msg}: {len(idx)} row(s), first at index {idx[0]}")
        n = len(self)
        for name in ("issue", "maturity", "settlement", "frequency", "day_count", "long_stub", "eom"):
            if len(getattr(self, name)) != n:
                raise BondValidationError(f"array {name} has length {len(getattr(self, name))}, expected {n}")
        check(self.maturity <= self.issue, "maturity must be after issue")
        check(self.settlement < self.issue, "settlement before issue")
        check(self.settlement >= self.maturity, "settlement on/after maturity")
        check(~np.isfinite(self.coupon) | (self.coupon < 0) | (self.coupon > 1), "coupon must be in [0, 1]")
        check(~np.isin(self.frequency, VALID_FREQUENCIES), f"frequency must be one of {VALID_FREQUENCIES}")
        check((self.day_count < 0) | (self.day_count > 4), "unknown day-count code")


# ------------------------------------------------------------------ yield-independent structure

@dataclass
class _Structure:
    w: np.ndarray            # fraction of current quasi period remaining
    n: np.ndarray            # grid dates after settlement (maturity included)
    k_fc: np.ndarray         # first coupon position counted back from maturity (maturity = 0)
    reg_cpn: np.ndarray      # regular coupon per 100
    first_cpn: np.ndarray    # first coupon per 100 (stub-aware)
    accrued: np.ndarray


def _count_after(target, mat_month, mat_day, roll, step):
    """Number of grid dates strictly after `target` (k = 0 .. count-1 satisfy g(k) > target)."""
    t_month = target.astype("datetime64[D]").astype("datetime64[M]").astype(np.int64)
    k = (mat_month - t_month) // step
    for _ in range(3):           # the month-based estimate is high by at most one
        too_far = _grid_date(mat_month, mat_day, roll, k * step) <= target
        if not too_far.any():
            break
        k = np.where(too_far, k - 1, k)
    for _ in range(3):           # defensive: should never trigger
        short = _grid_date(mat_month, mat_day, roll, (k + 1) * step) > target
        if not short.any():
            break
        k = np.where(short, k + 1, k)
    return k + 1


def _structure(b: BondBatch) -> _Structure:
    step = 12 // b.frequency
    mat_month = b.maturity.astype("datetime64[D]").astype("datetime64[M]").astype(np.int64)
    _, _, mat_day = _ymd(b.maturity)
    roll = b.eom & (mat_day == _days_in_month(mat_month))

    n = _count_after(b.settlement, mat_month, mat_day, roll, step)
    q_next = _grid_date(mat_month, mat_day, roll, (n - 1) * step)
    q_prev = _grid_date(mat_month, mat_day, roll, n * step)
    w = _period_days(b.settlement, q_next, b.day_count) / _period_days(q_prev, q_next, b.day_count)

    n_issue = _count_after(b.issue, mat_month, mat_day, roll, step)
    regular = _grid_date(mat_month, mat_day, roll, n_issue * step) == b.issue
    k_fc = np.where(~regular & b.long_stub & (n_issue >= 2), n_issue - 2, n_issue - 1)
    first_cpn_date = _grid_date(mat_month, mat_day, roll, k_fc * step)

    reg = 100.0 * b.coupon / b.frequency
    stub = 100.0 * b.coupon * _year_fraction(b.issue, first_cpn_date, b.day_count)
    first = np.where(regular, reg, stub)
    acc_start = np.where(b.settlement >= first_cpn_date, q_prev, b.issue)
    accrued = 100.0 * b.coupon * _year_fraction(acc_start, b.settlement, b.day_count)
    return _Structure(w, n, k_fc, reg, first, accrued)


def _chunks(n: np.ndarray):
    """Yield (row indices, width) with rows sorted by n and rows * width <= CHUNK_ELEMENTS."""
    order = np.argsort(n, kind="stable")
    sorted_n = n[order]
    start, total = 0, len(order)
    while start < total:
        lo, hi = 1, total - start          # largest r with r * sorted_n[start + r - 1] <= budget
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if mid * sorted_n[start + mid - 1] <= CHUNK_ELEMENTS:
                lo = mid
            else:
                hi = mid - 1
        idx = order[start:start + lo]
        yield idx, int(sorted_n[start + lo - 1])
        start += lo


class _ChunkKernel:
    """Cash-flow matrices for one chunk; evaluates price and derivatives for any yields."""

    def __init__(self, s: _Structure, idx: np.ndarray, width: int, freq: np.ndarray):
        self.f = freq[idx].astype(np.float64)
        n = s.n[idx]
        w = s.w[idx]
        j = np.arange(width)
        k = n[:, None] - 1 - j[None, :]              # position back from maturity
        valid = j[None, :] < n[:, None]
        k_fc = s.k_fc[idx][:, None]
        amount = np.where(k < k_fc, s.reg_cpn[idx][:, None],
                          np.where(k == k_fc, s.first_cpn[idx][:, None], 0.0))
        amount = np.where(valid, amount + np.where(k == 0, 100.0, 0.0), 0.0)
        self.E = w[:, None] + j[None, :]              # discount exponents, in periods
        self.A = amount
        self.last = n == 1                            # simple-interest final period (D6)
        self.w = w
        self.final_amount = amount[:, 0]

    def evaluate(self, y: np.ndarray, order: int, rows: np.ndarray | None = None):
        """Price and derivatives at yields y (for all rows, or the subset `rows`)."""
        if rows is None:
            f, E, A, last, w, final = self.f, self.E, self.A, self.last, self.w, self.final_amount
        else:
            f, E, A, last = self.f[rows], self.E[rows], self.A[rows], self.last[rows]
            w, final = self.w[rows], self.final_amount[rows]
        fy = y / f
        log_base = np.log1p(fy)
        # Padded cells (A == 0) get exponent 0 so extreme bracket yields cannot overflow to inf*0.
        pv = A * np.exp(np.where(A != 0.0, -E * log_base[:, None], 0.0))
        p = pv.sum(axis=1)
        if order == 0:
            d1 = d2 = tsum = None
        else:
            epv = E * pv
            tsum = epv.sum(axis=1)
            v = 1.0 / (1.0 + fy)
            d1 = -tsum * v / f
            d2 = ((E + 1.0) * epv).sum(axis=1) * v * v / (f * f) if order > 1 else None
            tsum = tsum / f
        if last.any():
            m = last
            a, tau = final[m], w[m] / f[m]
            denom = 1.0 + w[m] * fy[m]
            p[m] = a / denom
            if order:
                d1[m] = -a * tau / denom ** 2
                tsum[m] = tau * p[m]
                if order > 1:
                    d2[m] = 2.0 * a * tau * tau / denom ** 3
        return p, d1, d2, tsum


# ------------------------------------------------------------------ public API

def price_batch(batch: BondBatch, ytm, with_risk: bool = True) -> dict[str, np.ndarray]:
    """Clean/dirty/accrued (and optionally risk) for every bond at the given yields."""
    batch.validate()
    y = np.broadcast_to(np.asarray(ytm, dtype=np.float64), (len(batch),))
    bad = ~np.isfinite(y) | (y <= -batch.frequency)
    if bad.any():
        raise BondValidationError(f"yield <= -frequency or not finite: first at index {np.flatnonzero(bad)[0]}")
    s = _structure(batch)
    out = {k: np.empty(len(batch)) for k in ("dirty", "macaulay_duration", "modified_duration", "convexity", "dv01")}
    for idx, width in _chunks(s.n):
        ker = _ChunkKernel(s, idx, width, batch.frequency)
        p, d1, d2, tsum = ker.evaluate(y[idx], 2 if with_risk else 0)
        out["dirty"][idx] = p
        if with_risk:
            out["macaulay_duration"][idx] = tsum / p
            out["modified_duration"][idx] = -d1 / p
            out["convexity"][idx] = d2 / p
            out["dv01"][idx] = -d1 * 1e-4
    out["accrued"] = s.accrued
    out["clean"] = out["dirty"] - s.accrued
    out["ytm"] = np.array(y)
    if not with_risk:
        for k in ("macaulay_duration", "modified_duration", "convexity", "dv01"):
            del out[k]
    return out


def yield_identifiable(batch: BondBatch) -> np.ndarray:
    """False where price does not depend on yield (zero day-count time to the final cash flow)."""
    s = _structure(batch)
    return ~((s.n == 1) & (s.w == 0))


@dataclass
class SolverStats:
    iterations_mean: float
    iterations_max: int
    bisection_fallback_rate: float   # share of bonds that needed at least one bisection step


def yield_batch(batch: BondBatch, clean_price, xtol: float = 1e-14, max_iter: int = 100):
    """Yields for every bond from clean prices: safeguarded Newton (Newton steps inside a
    shrinking bracket, bisection when a step leaves it), the vectorizable form of D8."""
    batch.validate()
    price = np.broadcast_to(np.asarray(clean_price, dtype=np.float64), (len(batch),))
    s = _structure(batch)
    flat = (s.n == 1) & (s.w == 0)
    if flat.any():
        raise SolverError(f"yield undefined for {flat.sum()} bond(s): zero day-count time to the final cash flow "
                          f"(price does not depend on yield); first at index {np.flatnonzero(flat)[0]}")
    target_all = price + s.accrued
    if (~np.isfinite(target_all) | (target_all <= 0)).any():
        raise BondValidationError("non-positive or non-finite dirty price in batch")
    ytm = np.empty(len(batch))
    iters = np.zeros(len(batch), dtype=np.int64)
    bisected = np.zeros(len(batch), dtype=bool)
    for idx, width in _chunks(s.n):
        ker = _ChunkKernel(s, idx, width, batch.frequency)
        target = target_all[idx]
        lo = np.full(len(idx), YIELD_LO)
        hi = np.full(len(idx), YIELD_HI)
        p_lo, *_ = ker.evaluate(lo, 0)
        p_hi, *_ = ker.evaluate(hi, 0)
        out_of_range = (target > p_lo) | (target < p_hi)
        if out_of_range.any():
            raise SolverError(f"{out_of_range.sum()} price(s) outside the attainable range on yield bracket "
                              f"[{YIELD_LO}, {YIELD_HI}]; first at index {idx[np.flatnonzero(out_of_range)[0]]}")
        y = np.where(batch.coupon[idx] > 0, batch.coupon[idx], 0.05)
        act = np.arange(len(idx))                       # rows still iterating
        for it in range(1, max_iter + 1):
            ya = y[act]
            p, d1, _, _ = ker.evaluate(ya, 1, act)
            g = p - target[act]
            lo[act] = np.where(g > 0, ya, lo[act])      # price too high -> yield too low
            hi[act] = np.where(g < 0, ya, hi[act])
            y_newton = ya - g / d1
            tol = xtol * np.maximum(1.0, np.abs(ya))
            # Stop on a tiny step, or once the price error is at float64's noise floor
            # (a few ulps of the price): short bonds otherwise oscillate just above xtol.
            converged = (np.abs(y_newton - ya) <= tol) | (np.abs(g) <= 8 * _EPS * target[act])
            # A converged Newton step is accepted even if rounding puts it on a bracket
            # bound; otherwise the bracket's far end (often still 10) would be bisected to.
            inside = converged | ((y_newton >= lo[act]) & (y_newton <= hi[act]))
            y_new = np.where(inside, y_newton, 0.5 * (lo[act] + hi[act]))
            bisected[idx[act]] |= ~inside
            iters[idx[act]] += 1
            y[act] = y_new
            keep = ~converged
            act = act[keep]
            if act.size == 0:
                break
        else:
            raise SolverError(f"{act.size} yield(s) did not converge in {max_iter} iterations")
        ytm[idx] = y
    stats = SolverStats(float(iters.mean()) if len(iters) else 0.0, int(iters.max(initial=0)),
                        float(bisected.mean()) if len(bisected) else 0.0)
    return ytm, stats
