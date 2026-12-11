#!/usr/bin/env python3
"""Memory benchmark: solve a 1.2M-unknown PN junction and report peak RSS.

Run as a subprocess for a clean measurement:

    python scripts/memory_benchmark.py --nodes 400000 --budget-gib 1.1

Prints a JSON line with unknowns, peak RSS and budget; exit code 0 iff the
peak stayed under the budget.
"""
from __future__ import annotations

import argparse
import json
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", type=int, default=400_000,
                    help="mesh nodes (unknowns = 3 x nodes)")
    ap.add_argument("--budget-gib", type=float, default=1.1)
    ap.add_argument("--bias", type=float, default=0.2,
                    help="forward bias point to solve after equilibrium")
    args = ap.parse_args()

    from pnjunction import DeviceSpec, DDSolver, peak_rss_bytes

    budget = int(args.budget_gib * 2**30)
    spec = DeviceSpec(length_m=1e-4, na=1e22, nd=1e21, n_nodes=args.nodes,
                      mesh="uniform")
    t0 = time.perf_counter()
    solver = DDSolver(spec, memory_budget_bytes=budget)
    U, info_eq = solver.equilibrium()
    U, info_b = solver.solve_bias(args.bias, U)
    elapsed = time.perf_counter() - t0

    peak = peak_rss_bytes()
    report = {
        "nodes": solver.n,
        "unknowns": solver.nunk,
        "peak_rss_bytes": peak,
        "peak_rss_gib": peak / 2**30,
        "budget_gib": args.budget_gib,
        "under_budget": peak <= budget,
        "equilibrium_iters": info_eq.iterations,
        "bias_iters": info_b.iterations,
        "elapsed_s": round(elapsed, 2),
        "current_a_cm2": solver.terminal_current(U) / 1e4,
    }
    print(json.dumps(report))
    return 0 if peak <= budget else 1


if __name__ == "__main__":
    sys.exit(main())
