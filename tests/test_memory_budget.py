"""Acceptance: 1.2M unknowns under a 1.1 GiB process peak (内存峰值约束).

Runs the benchmark script in a subprocess for a clean RSS measurement.
Marked slow: the solve takes a few seconds.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.slow
def test_memory_budget_1p2m_unknowns():
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "memory_benchmark.py"),
         "--nodes", "400000", "--budget-gib", "1.1"],
        capture_output=True, text=True, cwd=ROOT, timeout=900,
        env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"})
    assert out.returncode == 0, f"benchmark failed:\n{out.stdout}\n{out.stderr}"
    report = json.loads(out.stdout.strip().splitlines()[-1])
    assert report["unknowns"] == 1_200_000
    assert report["under_budget"], (
        f"peak {report['peak_rss_gib']:.3f} GiB exceeds 1.1 GiB")
    print(f"\npeak RSS {report['peak_rss_gib']:.3f} GiB for "
          f"{report['unknowns']} unknowns (budget 1.1 GiB)")


@pytest.mark.slow
def test_memory_guard_trips_on_tiny_budget():
    """The in-solver guard fails the device (not the process) when the
    budget is set absurdly small."""
    from pnjunction import DeviceSpec, MemoryBudgetExceeded, DDSolver
    spec = DeviceSpec(length_m=2e-6, na=1e23, nd=1e22, n_nodes=2000)
    solver = DDSolver(spec, memory_budget_bytes=1)   # 1 byte: always trips
    with pytest.raises(MemoryBudgetExceeded):
        solver.equilibrium()
