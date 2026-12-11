"""Acceptance: reverse breakdown (反向击穿).

With impact ionization enabled, the reverse current must stay at the
leakage level and then rise sharply (orders of magnitude) near the
analytical breakdown voltage.
"""
import numpy as np
import pytest

from pnjunction import DeviceSpec, SweepEngine, SweepSegment


@pytest.fixture(scope="module")
def breakdown_result():
    # p+ / n- one-sided junction: BV ~ 26 V by the one-sided estimate
    spec = DeviceSpec(length_m=1e-5, na=1e24, nd=2e22, n_nodes=1200)
    eng = SweepEngine(spec, breakdown_current_a_cm2=1e-3)
    res = eng.run([SweepSegment(0.0, -45.0, -0.5)])
    return spec, res


def test_sweep_reaches_breakdown(breakdown_result):
    _, res = breakdown_result
    assert res.status == "ok"
    assert res.terminated_reason == "breakdown"


def test_current_rises_orders_of_magnitude(breakdown_result):
    """Avalanche multiplication: >= 4 decades from leakage to breakdown."""
    _, res = breakdown_result
    j = np.abs([p.current_a_cm2 for p in res.points])
    leakage = np.median(j[(j > 0)][:20])          # early reverse leakage
    assert j[-1] / leakage > 1e4, f"rise {j[-1]/leakage:.1e} < 1e4"


def test_breakdown_voltage_vs_estimate(breakdown_result):
    """BV (|J| = 1e-4 A/cm^2) within a factor 2 of the one-sided estimate."""
    spec, res = breakdown_result
    v = np.array([p.voltage_v for p in res.points])
    j = np.abs([p.current_a_cm2 for p in res.points])
    i = int(np.argmax(j >= 1e-4))
    bv_num = -v[i]
    bv_ref = spec.breakdown_voltage_onesided()
    assert 0.5 < bv_num / bv_ref < 2.0, f"BV={bv_num:.1f} V vs estimate {bv_ref:.1f} V"


def test_sharpness_of_onset(breakdown_result):
    """Current grows >= 2 decades within the last 5 V before breakdown."""
    _, res = breakdown_result
    v = np.array([p.voltage_v for p in res.points])
    j = np.abs([p.current_a_cm2 for p in res.points])
    j_end = j[-1]
    i5 = int(np.argmax(v <= v[-1] + 5.0))         # first point within 5 V of the end
    assert j_end / max(j[i5], 1e-30) > 1e2


def test_no_avalanche_no_breakdown():
    """Control: with the avalanche model off, no breakdown occurs."""
    spec = DeviceSpec(length_m=1e-5, na=1e24, nd=2e22, n_nodes=800)
    eng = SweepEngine(spec, solver_kwargs=dict(avalanche=False))
    res = eng.run([SweepSegment(0.0, -45.0, -1.0)])
    assert res.status == "ok"
    j = np.abs([p.current_a_cm2 for p in res.points])
    assert j[-1] < 1e-5, f"unexpected breakdown current {j[-1]:.2e}"
