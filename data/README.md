# Sample data

- `sample_bonds.csv`, `sample_bonds.json`: hand-built term sheets covering every supported convention,
  both presets, short/long stubs, a zero coupon, price inputs, negative and distressed yields, the final
  simple-interest period, a holiday calendar and a maturity on a holiday. They are inputs only; there are
  no reference prices in them.
- `sample_market.csv`: **synthetic** book-building observations (offered clean price, volume bid),
  generated from `Q = 500 * (P/100)^-2.4` with 5% log-normal noise (NumPy seed 7). Not real market data.
- `holidays/IN_FIXED_SAMPLE.txt`: fixed-date Indian national holidays only (26-Jan, 15-Aug, 2-Oct).
  Not an exchange calendar; replace with the official settlement calendar for real use.
- `reference/`: drop coordinator reference files here; `tests/test_golden.py` picks them up (see README).
