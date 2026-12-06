# AI Assistance Audit Log

Tools: Claude (Anthropic, Opus 5.5) used as a pair-programming assistant for code, tests and docs.
Every entry is a real flaw found during the build, recorded when it was found.

| # | Module | Flaw in AI output | How it was detected | Fix |
| --- | --- | --- | --- | --- |
| 1 | tests/test_pricing.py | Hand-worked 30/360 US accrual for 1-Sep-2023 to 29-Feb-2024 was given as 179 days. The SIA rule only moves D2 to 30 when *both* dates are end of February, so D2 stays 29: 360 - 7*30 + (29 - 1) = 178. | Re-derived the count by hand from the four 30U/360 rules before trusting the test; the engine's value (178) was right and the expectation was wrong. | Expectation corrected to 178 with the derivation written in the test comment. |
| 2 | tests/test_pricing.py | Hand-worked Decimal expectations were evaluated at Python's default 28-digit precision while the engine runs at 50 digits, so 1e-40 comparisons failed by ~1e-27 and a finite-difference convexity check failed by 2e-5 (catastrophic cancellation at 28 digits). | 6 failing tests; the residuals (~1e-27) matched 28-digit rounding, not a formula error. | `tests/conftest.py` sets the test-session Decimal precision to 50, matching `REFERENCE_PRECISION`. |
