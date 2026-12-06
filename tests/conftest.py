"""Shared test setup: hand-worked Decimal expectations use the engine's 50-digit precision."""

import decimal

decimal.getcontext().prec = 50
