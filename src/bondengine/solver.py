"""Yield solver: Newton from a duration-based start, Brent fallback on a bracket (D8).

Written over a generic number type: it uses only +, -, *, /, abs, comparisons and
integer literals, so the same code runs on ``Decimal`` (reference path) and ``float``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Generic, TypeVar

from .bond import SolverError

N = TypeVar("N")   # Decimal or float


@dataclass(frozen=True)
class SolveResult(Generic[N]):
    root: N
    iterations: int
    method: str        # "newton" or "brent"


def newton_then_brent(
    g: Callable[[N], tuple[N, N]],   # returns (g(y), g'(y)); g is decreasing in y for bonds
    y0: N, lo: N, hi: N, xtol: N, eps: N,
    max_newton: int = 30, max_brent: int = 300,
) -> SolveResult[N]:
    zero = y0 - y0
    y = y0
    used = 0
    for used in range(1, max_newton + 1):
        gy, dg = g(y)
        if gy == zero:
            return SolveResult(y, used, "newton")
        if dg == zero:
            break
        step = gy / dg
        y_new = y - step
        if not (lo < y_new < hi):
            break                     # Newton left the bracket: fall back
        y = y_new
        if abs(step) <= xtol:
            return SolveResult(y, used, "newton")
    root, n = brent(lambda x: g(x)[0], lo, hi, xtol, eps, max_brent)
    return SolveResult(root, used + n, "brent")


def brent(f: Callable[[N], N], a: N, b: N, xtol: N, eps: N, max_iter: int = 300) -> tuple[N, int]:
    """Brent's method (inverse quadratic / secant / bisection), after Numerical Recipes zbrent."""
    fa, fb = f(a), f(b)
    zero = fa - fa
    if (fa > zero and fb > zero) or (fa < zero and fb < zero):
        raise SolverError("target price is outside the range attainable on the yield bracket "
                          f"[{a}, {b}] (no sign change)")
    c, fc = b, fb
    d = e = b - a
    for it in range(1, max_iter + 1):
        if (fb > zero and fc > zero) or (fb < zero and fc < zero):
            c, fc = a, fa
            d = e = b - a
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tol1 = 2 * eps * abs(b) + xtol / 2
        xm = (c - b) / 2
        if abs(xm) <= tol1 or fb == zero:
            return b, it
        if abs(e) >= tol1 and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:                                    # secant
                p, q = 2 * xm * s, 1 - s
            else:                                         # inverse quadratic interpolation
                q, r = fa / fc, fb / fc
                p = s * (2 * xm * q * (q - r) - (b - a) * (r - 1))
                q = (q - 1) * (r - 1) * (s - 1)
            if p > zero:
                q = -q
            p = abs(p)
            if 2 * p < min(3 * xm * q - abs(tol1 * q), abs(e * q)):
                e, d = d, p / q                           # accept interpolation
            else:
                d = e = xm                                # bisect
        else:
            d = e = xm
        a, fa = b, fb
        b = b + d if abs(d) > tol1 else (b + tol1 if xm > zero else b - tol1)
        fb = f(b)
    raise SolverError(f"Brent did not converge in {max_iter} iterations")
