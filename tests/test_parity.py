"""Invariant 8: the vectorized float64 path agrees with the Decimal reference path.

D3 tolerance: 1e-9 absolute per 100 face on prices. Risk measures use tolerances
scaled to their magnitude (durations in years, convexity in years^2).
"""

from decimal import Decimal

import numpy as np
import pytest

from bondengine.pricing import yield_from_price
from bondengine.risk import analytics
from bondengine.synthetic import random_batch, to_bonds, yield_decimal, yields_float
from bondengine.vectorized import BondBatch, price_batch, yield_batch, yield_identifiable

PRICE_TOL = 1e-9


def _subset(batch, rows):
    return BondBatch(**{k: getattr(batch, k)[rows] for k in batch.__dataclass_fields__})


@pytest.mark.slow
def test_price_and_risk_parity_10k():
    batch, cbp, ycbp = random_batch(10_000, seed=20261206)
    fast = price_batch(batch, yields_float(ycbp))
    bonds, settles = to_bonds(batch, cbp)
    worst = {}
    for i, (b, s) in enumerate(zip(bonds, settles)):
        a = analytics(b, s, ytm=yield_decimal(ycbp[i]))
        for key, tol in (("dirty", PRICE_TOL), ("clean", PRICE_TOL), ("accrued", PRICE_TOL),
                         ("dv01", 1e-12), ("modified_duration", 1e-9), ("macaulay_duration", 1e-9),
                         ("convexity", 1e-7)):
            err = abs(float(getattr(a, key)) - fast[key][i])
            worst[key] = max(worst.get(key, 0.0), err)
            assert err <= tol, f"{key} mismatch on bond {i}: ref={getattr(a, key)} fast={fast[key][i]} ({b}, {s})"


@pytest.mark.slow
def test_yield_parity_and_round_trip():
    batch, cbp, ycbp = random_batch(1_500, seed=99)
    ok = yield_identifiable(batch)
    batch, cbp, ycbp = _subset(batch, ok), cbp[ok], ycbp[ok]
    y_true = yields_float(ycbp)
    clean = price_batch(batch, y_true, with_risk=False)["clean"]
    y_fast, _ = yield_batch(batch, clean)
    np.testing.assert_allclose(y_fast, y_true, rtol=0, atol=1e-10)
    bonds, settles = to_bonds(batch, cbp, range(300))
    for i, (b, s) in enumerate(zip(bonds, settles)):
        y_ref = yield_from_price(b, s, Decimal(repr(float(clean[i]))))
        assert abs(float(y_ref) - y_fast[i]) < 1e-10


def test_batch_validation_rejects_bad_rows():
    from bondengine.bond import BondValidationError
    batch, cbp, ycbp = random_batch(10, seed=1)
    batch.settlement[3] = batch.maturity[3]
    with pytest.raises(BondValidationError, match="first at index 3"):
        price_batch(batch, 0.05)
