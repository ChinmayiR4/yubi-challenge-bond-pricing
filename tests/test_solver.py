"""Solver behaviour: Newton path, Brent fallback (D8), generic over float and Decimal."""

import math
from datetime import date
from decimal import Decimal as D

import pytest

from bondengine.bond import Bond, SolverError
from bondengine.daycount import DayCount
from bondengine.pricing import price_from_yield, yield_from_price
from bondengine.solver import brent, newton_then_brent


def test_newton_diverges_on_arctan_and_brent_rescues():
    # Newton on -atan(y - 0.3) from y0 = 2 overshoots further each step (classic divergence).
    g = lambda y: (-math.atan(y - 0.3), -1.0 / (1.0 + (y - 0.3) ** 2))
    r = newton_then_brent(g, 2.0, -0.99, 10.0, 1e-15, 2.2e-16)
    assert r.method == "brent" and abs(r.root - 0.3) < 1e-14


def test_bond_where_newton_leaves_bracket():
    # 50% coupon priced at -50%: Newton from the coupon rate jumps below -0.99, Brent finishes.
    b = Bond("HI", date(2020, 1, 1), date(2050, 1, 1), D("0.5"), 2, DayCount.ACT_365F)
    s = date(2024, 6, 1)
    p = price_from_yield(b, s, D("-0.5")).clean
    r = yield_from_price(b, s, p, return_details=True)
    assert r.method == "brent"
    assert abs(r.root - D("-0.5")) < D("1e-25")
    assert r.iterations < 80
    rf = yield_from_price(b, s, float(p), num=float, return_details=True)      # same code on floats
    assert rf.method == "brent" and abs(rf.root + 0.5) < 1e-12


def test_ordinary_bond_uses_newton_in_few_steps():
    b = Bond("N", date(2020, 1, 1), date(2030, 1, 1), D("0.06"), 2, DayCount.THIRTY_360_US)
    r = yield_from_price(b, date(2024, 6, 1), D("97.5"), return_details=True)
    assert r.method == "newton" and r.iterations <= 8


def test_brent_requires_sign_change():
    with pytest.raises(SolverError, match="no sign change"):
        brent(lambda x: x * x + 1, -1.0, 1.0, 1e-12, 2.2e-16)


def test_brent_decimal():
    root, _ = brent(lambda x: x * x - 2, D(0), D(2), D("1e-40"), D("1e-48"))
    assert abs(root - D(2).sqrt()) < D("1e-39")
