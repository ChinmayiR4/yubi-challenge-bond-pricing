**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** Chinmayi Rajani

**Institution & Roll Identifier:** VIT-AP | 23BCE7222

**GitHub Repository Link:** https://github.com/ChinmayiR4/yubi-challenge-bond-pricing

**Target Commit Hash:** f8a5da23df7770c61373d1465c440773dcc3849d

## 1. Problem Definition
Price fixed-coupon and zero-coupon bonds from term sheets, deterministically and fast: conventions, schedules, accrued interest, price ↔ yield and risk. "Price elasticity of demand" is undefined in the brief, so we define it (section 4).

## 2. Solution Approach with use case
1. An analyst exports term sheets to CSV/JSON, optionally with a preset (`US_CORP`, `IN_CORP`).
2. `python -m bondengine price` validates every row against one schema; any error is reported by row and nothing is priced.
3. Each bond gets prices or yield, accrued, durations, convexity, DV01 and the next adjusted payment date.
4. Large books use `--engine fast` (~420k bonds/s); the default reference engine is exact.
5. `elasticity` fits demand from book-building data and returns the revenue-maximizing price.

Trade-offs: Python + NumPy over Rust (12-hour budget; NumPy beats the target 4x); two paths that check each other over one; typed errors over clamping.

## 3. User Interface Design
CLI plus a documented Python API. Output is deterministic CSV, rounded only at output (half-even, configurable).

## 4. System Architecture & Technical Approach
Schedules run backward from maturity. Grid dates before the first coupon are quasi-coupon dates, so short and long stubs price uniformly. With `w` the unexpired fraction of the current period, dirty = Σ CF_j(1+y/f)^-(w+j), with simple interest in the final period; accrued = 100·c·DCF(last coupon, settlement). Pricing uses unadjusted dates (street convention, also SEBI's RFQ rule); business days drive settlement and payment dates.

- **Reference path:** exact `Fraction` dates and 50-digit `Decimal`; analytic derivatives feed risk and the solver.
- **Solver:** Newton from the coupon rate (first step = duration estimate ΔP/(D·P)), with Brent on [-0.99, 10] whenever Newton leaves the bracket.
- **Fast path:** an independent NumPy implementation. Dates, stubs and day counts use vectorized datetime arithmetic. Cash flows sit in padded matrices with bonds sorted by remaining periods, so padding is small and memory bounded. Yields use bracket-safeguarded Newton.
- **Elasticity:** Q = Q0(P/P0)^-e, fitted by log-log OLS with a 95% CI. Revenue P·min(Q, supply) peaks at the clearing price if e > 1 and at the price cap if e < 1. Assumes constant e, independent observations and price as the only driver.

## 5. Invariants, Concurrency & Edge Conditions
Tested over seeded random bonds: yield→price→yield round trip; par at 100 on coupon dates; price strictly decreasing in yield; zero-coupon closed form; accrued zero on coupon dates and monotone within periods; dirty price continuous across coupon dates; schedule integrity; fast/reference parity ≤ 1e-9 per 100 on 10k bonds (observed 6e-14); byte-identical reruns; positive convexity; zero-coupon duration = maturity. Edge cases: settlement on a coupon date, one day before or after maturity, negative/zero/950% yields, holiday maturities, leap years, month ends, 100-year monthly bonds, percent-vs-decimal coupon slips. If 30/360 leaves zero discount time (settle on the 30th, mature on the 31st), the yield is undefined and we raise. Pricing is stateless, so batches shard freely.

## 6. Empirical Benchmarks & Performance Metrics
Xeon 2.3 GHz (2 vCPU), 7.8 GB RAM, Linux, Python 3.13.18, NumPy 2.5.3, one process, seed 20261206; distribution in `synthetic.py`.

| Measure | Result |
| --- | --- |
| Single bond, reference p50 / p95 / p99 | 128 / 568 / 971 µs |
| Single bond, vectorized batch of 1, p50 / p99 | 321 / 665 µs |
| Batch price + risk: 1k / 100k / 1M | 143k / 357k / 422k bonds/s |
| Speedup vs naive Python loop (100k) | 83x |
| Vectorized yields, 1M bonds | 179k/s, 5.4 mean iterations, 0% bisection |
| Reference solver, 2k bonds | 6.5 mean iterations, 0% Brent fallback |

## 7. Trade-Off Analysis & Scalability Limits
Padded matrices trade memory for contiguous vector work; exact Decimal costs ~75x throughput, so it serves correctness and small books. At 10x scale the bottlenecks are single-threaded NumPy, matrix width for long monthly bonds and Python-object CSV parsing. Remedies: process sharding, a columnar (Arrow/Parquet) reader feeding batch arrays, and a compiled per-bond kernel (Numba/Rust) instead of padding.

## 8. AI Assistance Audit Log
Claude (Anthropic) assisted with code, tests and docs; every module was reviewed line by line. `AI_AUDIT_LOG.md` records eight real flaws. Key case: the batch yield solver rejected Newton steps not strictly inside the bracket. Converging from one side, the far bound stayed at 10 (1000%), so a rounding-level step landing on the near bound triggered bisection toward 10, discarding a converged root. Benchmark stats exposed it (53-iteration maximum on bonds Newton solves in 6 steps). Accepting converged Newton steps first, plus a price noise-floor stop, cut bisection on 1M bonds to 0%.
