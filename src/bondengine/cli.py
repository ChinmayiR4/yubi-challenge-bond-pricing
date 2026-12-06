"""Command-line interface: file in, results out.

  python -m bondengine price      --input bonds.csv|json --output results.csv [--engine reference|fast]
  python -m bondengine elasticity --input market.csv --output fit.json [--price-min --price-max --supply]

Rows are validated against one schema (bond.SCHEMA_FIELDS). By default any invalid row
stops the run with every error listed and no output written (D12); --on-error skip
prices the valid rows and writes the rejected ones, with reasons, to <output>.errors.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path
from typing import Any

import numpy as np

from .bond import BondEngineError, PricingRequest, request_from_record
from .elasticity import ElasticityError, fit_constant_elasticity, revenue_maximizing_price
from .risk import analytics
from .vectorized import BondBatch, price_batch, yield_batch

OUTPUT_FIELDS = ("id", "settlement_date", "ytm", "clean_price", "dirty_price", "accrued_interest",
                 "macaulay_duration", "modified_duration", "convexity", "dv01",
                 "next_coupon_date", "next_payment_date", "dirty_amount")


def read_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text())
        if isinstance(data, dict):
            data = data.get("bonds")
        if not isinstance(data, list) or not all(isinstance(r, dict) for r in data):
            raise BondEngineError(f"{path}: expected a JSON list of bond objects (or {{\"bonds\": [...]}})")
        return data
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def as_decimal(x) -> Decimal:
    return x if isinstance(x, Decimal) else Decimal(repr(float(x)))


def fmt(x, decimals: int) -> str:
    """Round only here, at output (D4): half-even to `decimals` places, never '-0.000'."""
    q = as_decimal(x).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_EVEN)
    return str(abs(q) if q == 0 else q)


def _price_reference(reqs: list[PricingRequest]) -> list[dict[str, Any]]:
    out = []
    for r in reqs:
        a = analytics(r.bond, r.settlement, ytm=r.ytm, clean_price=r.clean_price)
        out.append(dict(ytm=a.ytm, clean_price=a.clean, dirty_price=a.dirty, accrued_interest=a.accrued,
                        macaulay_duration=a.macaulay_duration, modified_duration=a.modified_duration,
                        convexity=a.convexity, dv01=a.dv01, next_coupon=a.next_coupon))
    return out


def _price_fast(reqs: list[PricingRequest]) -> list[dict[str, Any]]:
    batch = BondBatch.from_bonds([r.bond for r in reqs], [r.settlement for r in reqs])
    ytm = np.array([float(r.ytm) if r.ytm is not None else np.nan for r in reqs])
    from_price = np.isnan(ytm)
    if from_price.any():
        rows = np.flatnonzero(from_price)
        sub = BondBatch(**{k: getattr(batch, k)[rows] for k in batch.__dataclass_fields__})
        ytm[rows], _ = yield_batch(sub, np.array([float(reqs[i].clean_price) for i in rows]))
    res = price_batch(batch, ytm)
    out = []
    for i, r in enumerate(reqs):
        nxt = next(d for d in r.bond.schedule.coupon_dates if d > r.settlement)
        out.append({k: res[src][i] for k, src in (
            ("ytm", "ytm"), ("clean_price", "clean"), ("dirty_price", "dirty"), ("accrued_interest", "accrued"),
            ("macaulay_duration", "macaulay_duration"), ("modified_duration", "modified_duration"),
            ("convexity", "convexity"), ("dv01", "dv01"))} | {"next_coupon": nxt})
    return out


def cmd_price(args: argparse.Namespace) -> int:
    records = read_records(Path(args.input))
    reqs, errors = [], []
    for rowno, rec in enumerate(records, start=1):
        try:
            reqs.append((rowno, request_from_record(rec, args.holiday_dir)))
        except BondEngineError as exc:
            errors.append((rowno, rec.get("id", ""), str(exc)))
    if errors and args.on_error == "fail":
        for rowno, _, msg in errors:
            print(f"row {rowno}: {msg}", file=sys.stderr)
        print(f"{len(errors)} invalid row(s); nothing written (use --on-error skip to price the rest)",
              file=sys.stderr)
        return 2

    priced = []
    engine = _price_reference if args.engine == "reference" else _price_fast
    if args.engine == "reference" or args.on_error == "skip":
        # Per-row so one unsolvable price is reported without losing the others.
        for rowno, req in reqs:
            try:
                priced.append((rowno, req, engine([req])[0]))
            except BondEngineError as exc:
                errors.append((rowno, req.bond.bond_id, str(exc)))
    else:
        try:
            results = engine([r for _, r in reqs]) if reqs else []
        except BondEngineError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        priced = [(rowno, req, res) for (rowno, req), res in zip(reqs, results)]
    if errors and args.on_error == "fail":
        for rowno, _, msg in errors:
            print(f"row {rowno}: {msg}", file=sys.stderr)
        return 2

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    d = args.decimals
    with out_path.open("w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(OUTPUT_FIELDS)
        for _, req, res in priced:
            b = req.bond
            nxt = res["next_coupon"]
            w.writerow([b.bond_id, req.settlement.isoformat()]
                       + [fmt(res[k], d) for k in ("ytm", "clean_price", "dirty_price", "accrued_interest",
                                                     "macaulay_duration", "modified_duration", "convexity",
                                                     "dv01")]
                       + [nxt.isoformat(), b.calendar.adjust(nxt, b.business_day_convention).isoformat(),
                          fmt(as_decimal(res["dirty_price"]) * b.face_value / 100, d)])
    if errors:
        err_path = out_path.with_suffix(".errors.csv")
        with err_path.open("w", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(("row", "id", "error"))
            w.writerows(sorted(errors))
        print(f"{len(errors)} row(s) rejected, see {err_path}", file=sys.stderr)
    print(f"priced {len(priced)} bond(s) with the {args.engine} engine -> {out_path}")
    return 0


def cmd_elasticity(args: argparse.Namespace) -> int:
    with Path(args.input).open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    try:
        prices = [float(r["price"]) for r in rows]
        volumes = [float(r["volume"]) for r in rows]
    except (KeyError, ValueError) as exc:
        print(f"error: market file needs numeric 'price' and 'volume' columns ({exc})", file=sys.stderr)
        return 2
    try:
        fit = fit_constant_elasticity(prices, volumes)
        result: dict[str, Any] = {"model": "Q = Q0 * (P/P0)^(-e)", "fit": fit.to_dict()}
        if args.price_min is not None and args.price_max is not None:
            opt = revenue_maximizing_price(fit, args.price_min, args.price_max, args.supply)
            result["revenue_optimum"] = {"price": opt.price, "quantity": opt.quantity,
                                         "revenue": opt.revenue, "regime": opt.regime,
                                         "price_bounds": [args.price_min, args.price_max],
                                         "supply": args.supply}
    except ElasticityError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    text = json.dumps(_round_floats(result, 10), indent=2, sort_keys=True)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n")
    print(f"elasticity e = {fit.elasticity:.4f} (95% CI {fit.ci95_low:.4f}..{fit.ci95_high:.4f}, "
          f"R^2 {fit.r_squared:.4f}, n={fit.n}) -> {out}")
    return 0


def _round_floats(obj, digits):
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, dict):
        return {k: _round_floats(v, digits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_floats(v, digits) for v in obj]
    return obj


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="bondengine", description="Deterministic bond pricing engine")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("price", help="price bonds from a CSV or JSON file")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--engine", choices=("reference", "fast"), default="reference",
                   help="reference: exact Decimal path (default); fast: vectorized float64 path")
    p.add_argument("--decimals", type=int, default=6, help="output rounding (D4), default 6")
    p.add_argument("--on-error", choices=("fail", "skip"), default="fail")
    p.add_argument("--holiday-dir", default="data/holidays",
                   help="folder of <CALENDAR>.txt holiday files (default data/holidays)")
    p.set_defaults(func=cmd_price)
    e = sub.add_parser("elasticity", help="fit demand elasticity from price/volume observations")
    e.add_argument("--input", required=True)
    e.add_argument("--output", required=True)
    e.add_argument("--price-min", type=float)
    e.add_argument("--price-max", type=float)
    e.add_argument("--supply", type=float)
    e.set_defaults(func=cmd_elasticity)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "decimals", 0) < 0 or getattr(args, "decimals", 0) > 20:
        print("error: --decimals must be 0..20", file=sys.stderr)
        return 2
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
