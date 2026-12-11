#!/usr/bin/env python3
"""End-to-end demo: PN-junction bias sweep for one wafer device.

Runs a forward + reverse sweep (with direction reversal), ingests every
point into SQLite, annotates decade crossings, and writes an HTML report.

    PYTHONPATH=. python scripts/run_demo.py --out /tmp/pn_demo
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/pn_demo", help="output directory")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from pnjunction import (DeviceSpec, IVStore, SweepEngine, SweepSegment)
    from pnjunction.plot import render_iv_report

    spec = DeviceSpec(length_m=2e-6, na=1e23, nd=1e22, n_nodes=1500)
    segments = [SweepSegment(0.0, 0.8, 0.05),      # forward
                SweepSegment(0.8, -12.0, -0.2)]    # direction reversal -> reverse

    store = IVStore(str(out / "iv.db"))
    run_id = store.start_run("demo-device", meta={
        "na": spec.na, "nd": spec.nd, "length_m": spec.length_m,
        "segments": [[s.v_start, s.v_stop, s.v_step] for s in segments]})

    lat = []
    t0 = time.perf_counter()
    eng = SweepEngine(spec, device_id="demo-device",
                      solver_kwargs=dict(avalanche=False),
                      on_point=lambda p: lat.append(store.ingest_point(run_id, p)))
    res = eng.run(segments)
    elapsed = time.perf_counter() - t0
    store.finish_run(run_id, res.status, res.error)

    lat = np.array(lat)
    print(f"sweep: {res.n_points} points in {elapsed:.1f}s -> {res.status} "
          f"({res.terminated_reason})")
    print(f"ingest: p50={np.percentile(lat, 50)*1e3:.3f} ms "
          f"p99={np.percentile(lat, 99)*1e3:.3f} ms")

    # curve data (JSON + CSV)
    curve = [{"v": p.voltage_v, "j_a_cm2": p.current_a_cm2,
              "converged": p.converged, "iters": p.iterations,
              "crossings": [c.to_dict() for c in p.crossings]}
             for p in res.points]
    (out / "iv_curve.json").write_text(json.dumps(
        {"device": "demo-device", "status": res.status, "points": curve},
        indent=1))
    with open(out / "iv_curve.csv", "w") as fh:
        fh.write("voltage_v,current_a_cm2,iterations,n_crossings\n")
        for p in res.points:
            fh.write(f"{p.voltage_v},{p.current_a_cm2},{p.iterations},"
                     f"{len(p.crossings)}\n")

    # density profiles at representative biases (re-solved by continuation)
    solver = eng.solver
    U = solver.U_eq
    profiles = []
    targets = [0.0, 0.4, 0.7, -1.0, -5.0, -12.0]
    ti = 0
    for p in res.points:
        while ti < len(targets) and abs(p.voltage_v - targets[ti]) < 0.26:
            U, _ = solver.solve_bias(p.voltage_v, U)
            n, pden = solver.densities(U)
            x = solver.mesh.x
            from pnjunction.crossings import carrier_crossings
            profiles.append({
                "v": p.voltage_v,
                "x_m": x.tolist(),
                "log_n": np.log10(np.maximum(n, 1.0)).tolist(),
                "log_p": np.log10(np.maximum(pden, 1.0)).tolist(),
                "crossings": [c.to_dict() for c in carrier_crossings(x, n, pden)],
            })
            ti += 1
    render_iv_report(
        [{"v": p.voltage_v, "j": p.current_a_cm2,
          "n_cross": len(p.crossings)} for p in res.points],
        profiles, str(out / "report.html"),
        title="PN 结偏压扫描 I-V 报告 (demo-device)")

    print(f"outputs: {out}/iv.db  iv_curve.json  iv_curve.csv  report.html")
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
