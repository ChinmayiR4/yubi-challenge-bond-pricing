"""Golden tests against coordinator reference prices, if any are supplied.

Drop CSV files into data/reference/. Each row uses the normal input schema (see
bond.SCHEMA_FIELDS) plus reference columns:
  reference_clean_price, reference_dirty_price, reference_accrued, reference_yield
  decimals   (precision the reference is quoted to; the check allows half a unit in the last place)
Any reference column may be blank. With no files the test skips with a message.
Nothing in the engine reads these files, so they can never leak into pricing.
"""

import csv
from decimal import Decimal
from pathlib import Path

import pytest

from bondengine.bond import SCHEMA_FIELDS, request_from_record
from bondengine.risk import analytics

ROOT = Path(__file__).resolve().parent.parent
REF_DIR = ROOT / "data" / "reference"
REF_COLS = {"reference_clean_price": "clean", "reference_dirty_price": "dirty",
            "reference_accrued": "accrued", "reference_yield": "ytm"}


def _cases():
    for path in sorted(REF_DIR.glob("*.csv")):
        with path.open(newline="") as fh:
            for rowno, row in enumerate(csv.DictReader(fh), start=2):
                yield pytest.param(row, id=f"{path.name}:{rowno}:{row.get('id', '')}")


CASES = list(_cases())


@pytest.mark.skipif(not CASES, reason="no reference files in data/reference/ (coordinator data not yet available)")
@pytest.mark.parametrize("row", CASES or [None])
def test_matches_reference(row):
    inputs = {k: v for k, v in row.items() if k in SCHEMA_FIELDS}
    req = request_from_record(inputs, ROOT / "data" / "holidays")
    a = analytics(req.bond, req.settlement, ytm=req.ytm, clean_price=req.clean_price)
    decimals = int(row.get("decimals") or 6)
    tol = Decimal(5) * Decimal(10) ** -(decimals + 1)
    checked = 0
    for col, attr in REF_COLS.items():
        if row.get(col, "").strip():
            ref = Decimal(row[col])
            got = getattr(a, attr)
            assert abs(got - ref) <= tol, f"{col}: engine {got} vs reference {ref} (tol {tol})"
            checked += 1
    assert checked, "row has no reference_* value to compare"
