# Bond Pricing Engine (Yubi Campus Challenge, Problem 1)

Deterministic, high-throughput pricing for fixed-coupon and zero-coupon bonds: clean/dirty
price, accrued interest, yield to maturity, Macaulay and modified duration, convexity, DV01,
plus a small price-elasticity-of-demand module. Two independent implementations (an exact
Decimal reference path and a vectorized NumPy fast path) are tested against each other.

## Run

```bash
make run          # builds the pinned Docker image and runs everything on the sample data (< 3 min)
```

That runs the test suite, prices `data/sample_bonds.csv` and `data/sample_bonds.json` with both
engines, fits elasticity on `data/sample_market.csv`, and runs a quick benchmark. Results land in `out/`.

Without Docker (Python 3.13, `pip install --no-deps -r requirements.lock`):

```bash
make run-local    # same pipeline
make test         # test suite only
make bench        # full benchmark: latency percentiles, 1k/100k/1M batches (about 70 s)
PYTHONPATH=src python -m bondengine price --input data/sample_bonds.csv --output out/r.csv [--engine fast]
PYTHONPATH=src python -m bondengine elasticity --input data/sample_market.csv --output out/e.json \
    --price-min 95 --price-max 105 --supply 450
```

## Architecture

```
CSV / JSON ──> bond.request_from_record ──> Bond + settlement + (yield | clean price)
               (one schema, typed errors)          │
                                                   ▼
                             schedule.generate_schedule (backward from maturity, stubs, EOM)
                                                   │
                     ┌─────────────────────────────┴─────────────────────────────┐
                     ▼                                                           ▼
     reference path (pricing.py, risk.py)                      fast path (vectorized.py)
     exact Fraction dates, 50-digit Decimal,                   NumPy date arithmetic, padded
     Newton + Brent solver (solver.py)                         cash-flow matrices sorted by length,
     = source of truth, used by tests                          safeguarded Newton for yields
                     └─────────────── parity ≤ 1e-9 per 100 ─────────────────────┘
                                                   ▼
                                   cli.py: rounded only at output ──> CSV
```

| Module | Responsibility |
| --- | --- |
| `daycount.py` | 30/360 US (SIA, with end-of-Feb rules), 30E/360, ACT/360, ACT/365F, ACT/ACT ISDA; exact `Fraction` results |
| `calendar.py` | Weekends + holiday file; Following, Modified Following, Preceding, Unadjusted; T+n settlement |
| `schedule.py` | Backward generation from maturity, end-of-month rule, short/long first stub, quasi-coupon grid |
| `bond.py` | `Bond` dataclass, validation, presets, CSV/JSON schema, typed exceptions |
| `pricing.py` | Reference price ↔ yield, accrued interest (generic over `Decimal` / `float`) |
| `solver.py` | Newton from a duration-based start with Brent fallback on [-0.99, 10] |
| `risk.py` | Macaulay/modified duration, convexity, DV01 from analytic derivatives |
| `vectorized.py` | Batch pricing and batch yields in float64 |
| `elasticity.py` | Constant-elasticity demand fit, arc elasticity, revenue-maximizing price |
| `synthetic.py` | Seeded random bonds for property tests and benchmarks |

## Formulation

Face 100, `f` coupons a year, `v = 1/(1 + y/f)`. Settlement `s` falls in quasi-coupon period
`[q_prev, q_next)` of the backward grid; `w = days(s, q_next) / days(q_prev, q_next)` with 30/360
days for the 30/360 family and actual days otherwise.

```
Dirty    = Σ_j CF_j · v^(w + j)            (j = 0 for q_next, ..., n-1 for maturity)
         = CF_last / (1 + w·y/f)           when only the final period remains (simple interest)
Accrued  = 100 · c · DCF(last coupon date or issue, s)
Clean    = Dirty − Accrued
D_mac    = Σ t_j·PV_j / Dirty, t_j = (w+j)/f;   D_mod = −P'/P;   Convexity = P''/P;   DV01 = −P' × 1e-4
```

Regular coupons are `100·c/f`; an irregular first coupon is `100·c·DCF(issue, first coupon)`;
quasi-coupon dates inside a long stub pay nothing but still count as discounting periods.

## Conventions and their alternatives

| Choice | What we do | Known alternative |
| --- | --- | --- |
| Numeric types (D2, D3) | Decimal (50 digits) reference + float64 fast path, parity ≤ 1e-9 per 100 | float only (no independent check) |
| Rounding (D4) | None internally; half-even at output, 6 dp default (`--decimals`) | per-cash-flow rounding if a term sheet demands it |
| Defaults (D5) | Every bond declares day count and frequency, or a preset | silent global default |
| Final period (D6) | Simple interest | compound with fractional exponent |
| Yield (D7) | Compounded at coupon frequency; zeros compound at their declared `frequency` | annual effective, continuous |
| Pricing dates | Unadjusted schedule dates (street convention; SEBI's RFQ yield-to-price also uses unadjusted due dates). Business days drive settlement and the reported `next_payment_date` | discount to adjusted payment dates |
| End of month | If maturity is the last day of its month and `eom=true` (default), all dates are month ends | `eom=false` keeps the day number |
| Accrued (ACT/365F, ACT/360) | Day-count form `c·days/basis`, so a full period can accrue slightly more or less than `c/f` | ICMA period-fraction form (stretch item) |
| `ACT/ACT` spelling | Mapped to ACT/ACT ISDA, the only ACT/ACT variant implemented | ACT/ACT ICMA (stretch) |
| Invalid input (D12) | Typed exceptions; the CLI writes nothing unless `--on-error skip` | clamp or warn |
| Undefined yield | Raise when the remaining day-count time is 0 (e.g. 30/360, settle 30th, mature 31st), since price does not depend on yield | return an arbitrary root |

Presets (provisional until reference data confirms them):
`US_CORP` = 30/360 US, semi-annual, Following, T+1. `IN_CORP` = ACT/ACT, annual, Following, T+1
(SEBI mandates Actual/Actual for listed corporate debt). SEBI computes each coupon from actual days
over 365/366; with annual coupons that matches our fixed `c/f`, but semi-annual SEBI coupons would differ slightly.

## Input schema

One row per bond (CSV header or JSON object keys):

| Field | Required | Notes |
| --- | --- | --- |
| `id` | yes | |
| `preset` | no | `US_CORP`, `IN_CORP`; explicit fields override it |
| `issue_date`, `maturity_date` | yes | ISO `YYYY-MM-DD` |
| `coupon_rate` | yes | decimal (0.0725 = 7.25%); > 1 is rejected as a likely percent slip; 0 = zero coupon |
| `frequency`, `day_count` | yes (or preset) | 1, 2, 4, 12; see day counts above |
| `business_day_convention`, `stub`, `eom` | no | defaults FOLLOWING, SHORT, true |
| `calendar` | no | `WEEKENDS` (default) or a file name in `data/holidays/` |
| `face_value` | no | default 100; prices are per 100, `dirty_amount` is scaled |
| `settlement_date` *or* `trade_date` (+ `settlement_days`, default 2) | yes | |
| `yield` *or* `clean_price` | exactly one | |

## Tests

`make test` runs 154 tests (many over thousands of random bonds) in about 8 s. They cover hand-worked and textbook values (Fabozzi 20-year 10% at
11% = 91.977), day-count rule tables, and these invariants over seeded random bonds: round trip,
par bond, strict monotonicity, zero-coupon closed form, accrued continuity, dirty-price continuity
across coupon dates, schedule integrity, parity on 10k bonds, byte-identical determinism, convexity
sign and zero duration = maturity. Edge cases and every validation error are tested too.
Expected values never come from the engine's own output. Property tests use seeded generators
rather than Hypothesis (no extra dependency; failures reproduce exactly).

### Golden tests (coordinator reference data)

Put CSV files in `data/reference/`: the input schema above plus any of `reference_clean_price`,
`reference_dirty_price`, `reference_accrued`, `reference_yield`, and `decimals` (precision quoted).
`tests/test_golden.py` checks each row to half a unit in the last quoted place and skips with a message
when the folder is empty. No engine code reads these files.

## Benchmarks

Full run (`make bench`), Intel Xeon @ 2.30 GHz, 2 vCPU, 7.8 GB RAM, Linux, Python 3.13.18, NumPy 2.5.3,
seed 20261206; bond distribution in `src/bondengine/synthetic.py`. Raw output: `bench/results_full.json`.

| Single-bond price from yield | p50 µs | p95 µs | p99 µs |
| --- | --- | --- | --- |
| Reference (Decimal) | 128 | 568 | 971 |
| Same algorithm in float | 58 | 400 | 694 |
| Vectorized, batch of 1 | 321 | 593 | 665 |

| Vectorized batch | price only (bonds/s) | price + risk (bonds/s) |
| --- | --- | --- |
| 1,000 | 168k | 143k |
| 100,000 | 416k | 357k |
| 1,000,000 | 449k | 422k |

Vectorized vs naive Python loop on 100k bonds: 83x. Yield solving: reference Newton averages
6.5 iterations with 0% Brent fallback on 2,000 random bonds; vectorized solver does 179k
bonds/s on 1M bonds, 5.4 mean iterations, max round-trip error 1.3e-13. Repeated runs on this
shared VM vary by about 10%.

## Continuous integration

`.github/workflows/ci.yml` runs on every push: the full test suite with warnings as errors, and a
clean-machine `make run` (Docker build from the pinned image and lockfile, then the whole pipeline)
that fails if it takes longer than 180 s or if the two engines' outputs differ.

## Notes

- Python 3.13 instead of the 3.12 in decision D1: the container pins the exact interpreter the suite was run on.
- Determinism: the reference engine is exact (rational dates, 50-digit Decimal), so it gives identical output on
  any machine. The fast engine is byte-identical run to run on the same image and CPU; across CPU types NumPy's
  `exp` may differ in the last bit, which the 6-decimal output rounding absorbs except at exact rounding ties.
- `AI_AUDIT_LOG.md` records every flaw found in AI-generated code during the build.
