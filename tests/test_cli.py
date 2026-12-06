"""CLI end to end, including invariant 9 (determinism: byte-identical output)."""

import json
from pathlib import Path

import pytest

from bondengine.cli import fmt, main

DATA = Path(__file__).resolve().parent.parent / "data"
HOL = str(DATA / "holidays")


def run_price(tmp_path, src, engine="reference", extra=()):
    out = tmp_path / f"out_{engine}.csv"
    code = main(["price", "--input", str(src), "--output", str(out), "--engine", engine,
                 "--holiday-dir", HOL, *extra])
    return code, out


def test_sample_csv_both_engines_agree(tmp_path):
    code_r, ref = run_price(tmp_path, DATA / "sample_bonds.csv", "reference")
    code_f, fast = run_price(tmp_path, DATA / "sample_bonds.csv", "fast")
    assert code_r == code_f == 0
    assert ref.read_bytes() == fast.read_bytes()       # agree to all 6 output decimals
    assert len(ref.read_text().splitlines()) == 18


def test_determinism_byte_identical(tmp_path):
    _, a = run_price(tmp_path / "a", DATA / "sample_bonds.csv")
    _, b = run_price(tmp_path / "b", DATA / "sample_bonds.csv")
    assert a.read_bytes() == b.read_bytes()


def test_json_input(tmp_path):
    code, out = run_price(tmp_path, DATA / "sample_bonds.json")
    assert code == 0 and out.read_text().count("\n") == 4


def test_invalid_rows_fail_loudly(tmp_path, capsys):
    src = tmp_path / "bad.csv"
    src.write_text("id,issue_date,maturity_date,coupon_rate,frequency,day_count,settlement_date,yield\n"
                   "OK,2024-01-15,2030-01-15,0.05,2,ACT/360,2026-12-08,0.05\n"
                   "PCT,2024-01-15,2030-01-15,5,2,ACT/360,2026-12-08,0.05\n"
                   "FREQ,2024-01-15,2030-01-15,0.05,3,ACT/360,2026-12-08,0.05\n"
                   "MATURED,2020-01-15,2025-01-15,0.05,2,ACT/360,2026-12-08,0.05\n")
    code, out = run_price(tmp_path, src)
    err = capsys.readouterr().err
    assert code == 2 and not out.exists()
    assert "row 2" in err and "decimals" in err and "row 3" in err and "row 4" in err
    code, out = run_price(tmp_path, src, extra=("--on-error", "skip"))
    assert code == 0 and out.read_text().count("\n") == 2
    assert out.with_suffix(".errors.csv").read_text().count("\n") == 4


def test_unknown_column_rejected(tmp_path, capsys):
    src = tmp_path / "bad.csv"
    src.write_text("id,issue_date,maturity_date,coupon,frequency,day_count,settlement_date,yield\n"
                   "X,2024-01-15,2030-01-15,0.05,2,ACT/360,2026-12-08,0.05\n")
    code, _ = run_price(tmp_path, src)
    assert code == 2 and "unknown field" in capsys.readouterr().err


def test_elasticity_command(tmp_path):
    out = tmp_path / "el.json"
    assert main(["elasticity", "--input", str(DATA / "sample_market.csv"), "--output", str(out),
                 "--price-min", "95", "--price-max", "105", "--supply", "450"]) == 0
    res = json.loads(out.read_text())
    assert res["fit"]["ci95_low"] < 2.4 < res["fit"]["ci95_high"]   # true elasticity of the synthetic data


@pytest.mark.parametrize("x, d, s", [(1.23456749, 6, "1.234567"), (-1e-9, 6, "0.000000"), (2.5, 0, "2")])
def test_output_rounding(x, d, s):
    assert fmt(x, d) == s
