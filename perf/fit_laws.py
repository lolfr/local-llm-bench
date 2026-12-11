#!/usr/bin/env python3
"""Recompute the two throughput "laws" of the test machine from the measurement CSVs.

Decode (memory-bandwidth bound): a dense model reads all its weights for every
generated token, so

    decode_tok_s  ~=  B / (GB read per token)

with B the effective memory bandwidth. We fit B by least squares on
tok/s = B * x, x = 1 / GB (no intercept), and also report the free log-log slope
(-1 expected if the law holds).

Prefill (compute bound): N prompt tokens are processed in one pass, the weights
are read once for N tokens, and the GPU's arithmetic throughput saturates:

    prefill_tok_s  ~=  C / (2 * N_active_params)

with C the effective FLOP/s (2 FLOPs per parameter per token).

Rows with in_fit=0 are out-of-sample checks: they are not used for the fit; the
script prints what the fitted law implies for them.

  python3 perf/fit_laws.py [--decode perf/decode_bandwidth.csv] [--prefill perf/prefill_compute.csv]
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fit_through_origin(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Least squares for y = k * x. Returns (k, R^2 computed around the mean of y)."""
    k = sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)
    mean = sum(ys) / len(ys)
    ss_res = sum((y - k * x) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - mean) ** 2 for y in ys)
    return k, (1 - ss_res / ss_tot) if ss_tot else float("nan")


def loglog_slope(xs: list[float], ys: list[float]) -> float:
    """Ordinary least-squares slope of log(y) against log(x)."""
    lx, ly = [math.log(x) for x in xs], [math.log(y) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def decode_fit(rows: list[dict]) -> dict:
    fit = [r for r in rows if r["in_fit"] == "1"]
    gb = [float(r["gb_read_per_token"]) for r in fit]
    tps = [float(r["decode_tok_s"]) for r in fit]
    b, r2 = fit_through_origin([1 / g for g in gb], tps)
    implied = [g * t for g, t in zip(gb, tps)]
    return {"B_gb_s": b, "r2": r2, "loglog_slope": loglog_slope(gb, tps),
            "implied_min": min(implied), "implied_max": max(implied), "n": len(fit),
            "rows": list(zip(fit, implied))}


def prefill_fit(rows: list[dict]) -> dict:
    fit = [r for r in rows if r["in_fit"] == "1"]
    flop_per_tok = [2 * float(r["active_params_billion"]) * 1e9 for r in fit]
    tps = [float(r["prefill_tok_s"]) for r in fit]
    c, r2 = fit_through_origin([1 / f for f in flop_per_tok], tps)
    return {"C_flops": c, "r2": r2, "n": len(fit),
            "rows": [(r, f * t) for r, f, t in zip(fit, flop_per_tok, tps)]}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decode", default=str(HERE / "decode_bandwidth.csv"))
    ap.add_argument("--prefill", default=str(HERE / "prefill_compute.csv"))
    a = ap.parse_args(argv)

    drows = read(a.decode)
    d = decode_fit(drows)
    print("== Decode: tok/s = B / (GB read per token)")
    print(f"{'model':16} {'GB/tok':>7} {'tok/s':>7} {'GB/s implied':>13} {'fit tok/s':>10}")
    for r, imp in d["rows"]:
        g = float(r["gb_read_per_token"])
        print(f"{r['model']:16} {g:7.2f} {float(r['decode_tok_s']):7.1f} {imp:13.1f} {d['B_gb_s'] / g:10.1f}")
    print(f"fit (n={d['n']}): B = {d['B_gb_s']:.1f} GB/s, R^2 = {d['r2']:.3f}; "
          f"implied bandwidth per point {d['implied_min']:.0f}-{d['implied_max']:.0f} GB/s; "
          f"free log-log slope = {d['loglog_slope']:.2f} (law predicts -1)")
    for r in drows:
        if r["in_fit"] != "1" and r["decode_tok_s"]:
            t = float(r["decode_tok_s"])
            print(f"out-of-sample {r['model']}: {t:g} tok/s -> implies {d['B_gb_s'] / t:.2f} GB read per token "
                  f"at the fitted B ({r['note']})")

    prows = read(a.prefill)
    p = prefill_fit(prows)
    print("\n== Prefill: tok/s = C / (2 x active params)")
    for r, flops in p["rows"]:
        print(f"{r['model']:16} {float(r['active_params_billion']):5.0f}B {float(r['prefill_tok_s']):7.0f} tok/s "
              f"-> {flops / 1e12:.2f} TFLOP/s implied")
    print(f"fit (n={p['n']}): C = {p['C_flops'] / 1e12:.2f} TFLOP/s, R^2 = {p['r2']:.3f}")
    for r in prows:
        if r["in_fit"] != "1":
            n = float(r["active_params_billion"]) * 1e9
            print(f"out-of-sample {r['model']}: predicted {p['C_flops'] / (2 * n):.0f} tok/s, "
                  f"measured {float(r['prefill_tok_s']):.0f} ({r['note']})")


if __name__ == "__main__":
    main()
