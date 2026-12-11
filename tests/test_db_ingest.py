"""Acceptance: single-point DB ingestion p99 < 12 ms (单点入库 p99 < 12 ms)."""
import numpy as np
import pytest

from pnjunction import IVStore
from pnjunction.models import BiasPoint, Crossing

P99_BUDGET_S = 12e-3
N_POINTS = 2000


def _point(i: int) -> BiasPoint:
    return BiasPoint(
        voltage_v=-0.01 * i,
        current_a_cm2=-1e-8 * i,
        jn_a_cm2=-5e-9 * i,
        jp_a_cm2=-5e-9 * i,
        converged=True,
        iterations=5,
        solve_time_s=0.01,
        crossings=[Crossing("electron", 12.0, 1e-6 + i * 1e-12, "rising"),
                   Crossing("hole", 9.0, 1.1e-6, "falling")])


def test_ingest_p99_under_budget(tmp_path):
    store = IVStore(str(tmp_path / "iv.db"))
    run_id = store.start_run("dev-p99", meta={"purpose": "p99 test"})
    lat = np.empty(N_POINTS)
    for i in range(N_POINTS):
        lat[i] = store.ingest_point(run_id, _point(i))
    store.finish_run(run_id, "ok")

    p50 = float(np.percentile(lat, 50))
    p99 = float(np.percentile(lat, 99))
    print(f"\ningest latency: p50={p50*1e3:.3f} ms  p99={p99*1e3:.3f} ms  "
          f"max={lat.max()*1e3:.3f} ms  (budget p99 < {P99_BUDGET_S*1e3:.0f} ms)")
    assert p99 < P99_BUDGET_S

    # data round-trip
    curve = store.fetch_curve(run_id)
    assert len(curve) == N_POINTS
    assert curve[17]["seq"] == 17
    assert curve[17]["voltage_v"] == pytest.approx(-0.17)
    assert curve[17]["crossings"][0]["carrier"] == "electron"
    assert store.run_status(run_id)["status"] == "ok"
    store.close()


def test_ingest_batch_and_concurrent_runs(tmp_path):
    store = IVStore(str(tmp_path / "iv2.db"))
    ra = store.start_run("dev-A")
    rb = store.start_run("dev-B")
    pts = [_point(i) for i in range(50)]
    store.ingest_points(ra, pts)               # bulk path
    for p in pts[:10]:
        store.ingest_point(rb, p)              # interleaved single path
    assert len(store.fetch_curve(ra)) == 50
    assert len(store.fetch_curve(rb)) == 10
    # sequences are independent per run
    assert [r["seq"] for r in store.fetch_curve(rb)] == list(range(10))
    store.close()
