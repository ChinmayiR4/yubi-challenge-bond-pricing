"""Risk measures from the same analytic derivatives the solver uses.

  Macaulay duration  D_mac = sum(t_i * PV_i) / P_dirty,  t_i = (w + j)/f years
  Modified duration  D_mod = -(1/P) dP/dy   (= D_mac / (1 + y/f) for n >= 2 periods)
  Convexity          C     =  (1/P) d2P/dy2
  DV01               = -dP/dy * 0.0001, per 100 face (price change for a 1bp yield drop)

D_mod is computed as the true derivative of the pricing function rather than by the
D_mac/(1+y/f) shortcut, so it stays exact in the simple-interest final period too.
"""

from __future__ import annotations

import decimal
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Callable

from .bond import Bond
from .pricing import _ctx, _to, cashflow_view, dirty_and_derivatives, to_num, yield_from_price


@dataclass(frozen=True)
class Analytics:
    ytm: Decimal
    dirty: Decimal
    clean: Decimal
    accrued: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal
    next_coupon: date
    solver_iterations: int = 0
    solver_method: str = ""


def analytics(bond: Bond, settlement: date, ytm=None, clean_price=None,
              num: Callable = Decimal) -> Analytics:
    """Full analytics from either a yield or a clean price (exactly one must be given)."""
    if (ytm is None) == (clean_price is None):
        raise ValueError("give exactly one of ytm or clean_price")
    iters, method = 0, ""
    with decimal.localcontext(_ctx()):
        if clean_price is not None:
            res = yield_from_price(bond, settlement, clean_price, num, return_details=True)
            y, iters, method = res.root, res.iterations, res.method
        else:
            y = to_num(ytm, num)
        view = cashflow_view(bond, settlement)
        p, d1, d2, tpv = dirty_and_derivatives(view, y, bond.frequency, num, order=2)
        ai = _to(num, view.accrued)
        return Analytics(
            ytm=y, dirty=p, clean=p - ai, accrued=ai,
            macaulay_duration=tpv / p,
            modified_duration=-d1 / p,
            convexity=d2 / p,
            dv01=-d1 / num(10000),
            next_coupon=view.next_coupon,
            solver_iterations=iters, solver_method=method,
        )
