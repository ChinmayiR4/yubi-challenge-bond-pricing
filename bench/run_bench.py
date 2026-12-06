"""Latency and throughput benchmarks.

  python bench/run_bench.py            full run (make bench)
  python bench/run_bench.py --quick    reduced sizes, used by `make run` (< 1 minute)

Measures: single-bond price-from-yield latency (p50/p95/p99) for the Decimal reference
path, the same algorithm in float (naive scalar), and the vectorized path called with
one bond; batch throughput of the vectorized path at 1k / 100k / 1M bonds; speedup over
a naive Python loop; solver iteration counts and fallback rates. Bonds come from
bondengine.synthetic (seeded; distribution in its docstring).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from bondengine import synthetic  # noqa: E402
from bondengine.pricing import price_from_yield, yield_from_price  # noqa: E402
from bondengine.synthetic import random_batch, to_bonds, yield_decimal, yields_float  # noqa: E402
from bondengine.vectorized import BondBatch, price_batch, yield_batch, yield_identifiable  # noqa: E402

SEED = 20261206


def environment() -> dict:
    cpu = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    try:
        ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        ram_gb = float("nan")
    return {"cpu": cpu, "logical_cpus": os.cpu_count(), "ram_gb": round(ram_gb, 1),
            "os": platform.platform(), "python": platform.python_version(), "numpy": np.__version__,
            "seed": SEED, "threads_note": "single process; NumPy elementwise ops are single-threaded",
            "bond_distribution": " ".join(synthetic.__doc__.split())}


def percentiles(ns: list[int]) -> dict:
    a = np.array(ns, dtype=np.float64) / 1000.0     # microseconds
    return {"calls": len(a), "p50_us": round(float(np.percentile(a, 50)), 2),
            "p95_us": round(float(np.percentile(a, 95)), 2), "p99_us": round(float(np.percentile(a, 99)), 2),
            "mean_us": round(float(a.mean()), 2)}


def latency(fn, args_list, calls: int) -> dict:
    for a in args_list[:50]:                         # warm-up
        fn(*a)
    out, m = [], len(args_list)
    for i in range(calls):
        a = args_list[i % m]
        t0 = time.perf_counter_ns()
        fn(*a)
        out.append(time.perf_counter_ns() - t0)
    return percentiles(out)


def best_of(fn, repeats: int) -> float:
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--output", default="out/bench.json")
    args = ap.parse_args()
    q = args.quick
    sizes = dict(
        lat_ref=1_000 if q else 20_000, lat_float=5_000 if q else 100_000, lat_fast1=2_000 if q else 20_000,
        batches=(1_000, 100_000) if q else (1_000, 100_000, 1_000_000),
        naive=10_000 if q else 100_000, ref_loop=1_000 if q else 10_000,
        solver_ref=200 if q else 2_000, solver_fast=100_000 if q else 1_000_000, repeats=2 if q else 3,
    )
    res: dict = {"mode": "quick" if q else "full", "environment": environment(), "sizes": sizes}

    # Pool of bonds for single-bond calls.
    pool_batch, pool_cbp, pool_y = random_batch(2_000, seed=SEED)
    bonds, settles = to_bonds(pool_batch, pool_cbp)
    ref_args = [(b, s, yield_decimal(pool_y[i])) for i, (b, s) in enumerate(zip(bonds, settles))]
    float_args = [(b, s, float(yields_float(pool_y[i:i + 1])[0]), float) for i, (b, s) in enumerate(zip(bonds, settles))]
    one_batches = [(BondBatch(**{k: getattr(pool_batch, k)[i:i + 1] for k in pool_batch.__dataclass_fields__}),
                    yields_float(pool_y[i:i + 1]), False) for i in range(len(bonds))]

    print("single-bond latency ...", flush=True)
    res["latency_price_from_yield"] = {
        "reference_decimal": latency(price_from_yield, ref_args, sizes["lat_ref"]),
        "scalar_float_same_algorithm": latency(price_from_yield, float_args, sizes["lat_float"]),
        "vectorized_batch_of_1": latency(price_batch, one_batches, sizes["lat_fast1"]),
    }

    print("batch throughput ...", flush=True)
    thr = {}
    for n in sizes["batches"]:
        b, _, y = random_batch(n, seed=SEED + n)
        yf = yields_float(y)
        t_price = best_of(lambda: price_batch(b, yf, with_risk=False), sizes["repeats"])
        t_risk = best_of(lambda: price_batch(b, yf, with_risk=True), sizes["repeats"])
        thr[str(n)] = {"price_only_bonds_per_s": round(n / t_price), "price_and_risk_bonds_per_s": round(n / t_risk),
                       "price_and_risk_seconds": round(t_risk, 4)}
    res["batch_throughput_vectorized"] = thr

    print("naive loop baseline ...", flush=True)
    nb, ncbp, ny = random_batch(sizes["naive"], seed=SEED + 7)
    nbonds, nsettles = to_bonds(nb, ncbp)
    nyf = yields_float(ny)
    t0 = time.perf_counter()
    for i in range(len(nbonds)):
        price_from_yield(nbonds[i], nsettles[i], float(nyf[i]), float)
    t_naive = time.perf_counter() - t0
    t_vec = best_of(lambda: price_batch(nb, nyf, with_risk=False), sizes["repeats"])
    t0 = time.perf_counter()
    for i in range(sizes["ref_loop"]):
        price_from_yield(nbonds[i], nsettles[i], yield_decimal(ny[i]))
    t_ref = time.perf_counter() - t0
    res["speedup"] = {
        "bonds": sizes["naive"],
        "naive_python_float_loop_bonds_per_s": round(sizes["naive"] / t_naive),
        "reference_decimal_loop_bonds_per_s": round(sizes["ref_loop"] / t_ref),
        "vectorized_bonds_per_s": round(sizes["naive"] / t_vec),
        "speedup_vs_naive_float_loop": round(t_naive / t_vec, 1),
        "speedup_vs_decimal_loop": round((t_ref / sizes["ref_loop"]) / (t_vec / sizes["naive"]), 1),
    }

    print("solver statistics ...", flush=True)
    sb, scbp, sy = random_batch(sizes["solver_ref"], seed=SEED + 11)
    ok = np.flatnonzero(yield_identifiable(sb))
    sbonds, ssettles = to_bonds(sb, scbp, ok)
    iters, brent, worst = [], 0, 0.0
    t0 = time.perf_counter()
    for i, b, s in zip(ok, sbonds, ssettles):
        y = yield_decimal(sy[i])
        clean = price_from_yield(b, s, y).clean
        r = yield_from_price(b, s, clean, return_details=True)
        iters.append(r.iterations)
        brent += r.method == "brent"
        worst = max(worst, float(abs(r.root - y)))
    t_solve = time.perf_counter() - t0
    fb_all, _, fy_all = random_batch(sizes["solver_fast"], seed=SEED + 13)
    mask = yield_identifiable(fb_all)        # drop the rare bonds whose yield is undefined
    fb = BondBatch(**{k: getattr(fb_all, k)[mask] for k in fb_all.__dataclass_fields__})
    fy = yields_float(fy_all)[mask]
    clean = price_batch(fb, fy, with_risk=False)["clean"]
    t0 = time.perf_counter()
    yv, st = yield_batch(fb, clean)
    t_fast = time.perf_counter() - t0
    res["solver"] = {
        "reference_newton_brent": {"bonds": len(iters), "mean_iterations": round(float(np.mean(iters)), 2),
                                   "max_iterations": int(np.max(iters)), "brent_fallback_rate": brent / len(iters),
                                   "max_round_trip_error": worst,
                                   "bonds_per_s": round(len(iters) / t_solve)},
        "vectorized_safeguarded_newton": {"bonds": len(fb), "mean_iterations": round(st.iterations_mean, 2),
                                          "max_iterations": st.iterations_max,
                                          "bisection_fallback_rate": st.bisection_fallback_rate,
                                          "max_round_trip_error": float(np.abs(yv - fy).max()),
                                          "bonds_per_s": round(len(fb) / t_fast)},
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    report(res)
    print(f"\nwritten to {out}")


def report(r: dict) -> None:
    e = r["environment"]
    print(f"\nEnvironment: {e['cpu']} ({e['logical_cpus']} logical CPUs), {e['ram_gb']} GB RAM, "
          f"{e['os']}, Python {e['python']}, NumPy {e['numpy']}, seed {e['seed']}")
    print("\nSingle-bond price-from-yield latency (microseconds)")
    print(f"{'path':32} {'calls':>8} {'p50':>9} {'p95':>9} {'p99':>9}")
    for k, v in r["latency_price_from_yield"].items():
        print(f"{k:32} {v['calls']:>8} {v['p50_us']:>9} {v['p95_us']:>9} {v['p99_us']:>9}")
    print("\nVectorized batch throughput (bonds/s)")
    for n, v in r["batch_throughput_vectorized"].items():
        print(f"  {int(n):>9,} bonds: price {v['price_only_bonds_per_s']:>11,}   price+risk {v['price_and_risk_bonds_per_s']:>11,}")
    s = r["speedup"]
    print(f"\nSpeedup on {s['bonds']:,} bonds: {s['speedup_vs_naive_float_loop']}x vs naive float loop "
          f"({s['naive_python_float_loop_bonds_per_s']:,}/s), {s['speedup_vs_decimal_loop']}x vs Decimal loop "
          f"({s['reference_decimal_loop_bonds_per_s']:,}/s)")
    for k, v in r["solver"].items():
        print(f"Solver {k}: {v}")


if __name__ == "__main__":
    main()
