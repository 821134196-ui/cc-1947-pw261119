"""Acceptance: sweep voltage direction reversal (扫描电压方向反转).

A chained sweep 0 -> +0.8 -> -10 V must traverse the reversal smoothly
and reproduce the same I-V points as independent single-direction sweeps
(the static model is path-independent).
"""
import numpy as np
import pytest

from pnjunction import DeviceSpec, SweepEngine, SweepSegment

ABS_TOL = 1e-9      # A/cm^2, for near-zero (leakage) currents
REL_TOL = 2e-2      # 2% for significant currents


def _curve(res):
    return {round(p.voltage_v, 6): p.current_a_cm2 for p in res.points}


def _assert_same_curve(ca, cb):
    common = sorted(set(ca) & set(cb))
    assert common, "no common voltage points"
    for v in common:
        a, b = ca[v], cb[v]
        if max(abs(a), abs(b)) < ABS_TOL:
            assert abs(a - b) < ABS_TOL, f"V={v}: {a} vs {b}"
        else:
            assert abs(a - b) < REL_TOL * max(abs(a), abs(b)), f"V={v}: {a} vs {b}"


@pytest.fixture(scope="module")
def reversal_spec():
    return DeviceSpec(length_m=2e-6, na=1e23, nd=1e22, n_nodes=1200)


def test_direction_reversal(reversal_spec):
    kwargs = dict(avalanche=False)
    # chained: forward to +0.8 V, then reverse direction down to -10 V
    eng_a = SweepEngine(reversal_spec, solver_kwargs=kwargs)
    res_a = eng_a.run([SweepSegment(0.0, 0.8, 0.05),
                       SweepSegment(0.8, -10.0, -0.2)])
    assert res_a.status == "ok", res_a.error
    assert all(p.converged for p in res_a.points)

    # reference: pure forward and pure reverse sweeps
    eng_f = SweepEngine(reversal_spec, solver_kwargs=kwargs)
    res_f = eng_f.run([SweepSegment(0.0, 0.8, 0.05)])
    eng_r = SweepEngine(reversal_spec, solver_kwargs=kwargs)
    res_r = eng_r.run([SweepSegment(0.0, -10.0, -0.2)])
    assert res_f.status == "ok" and res_r.status == "ok"

    ca, cf, cr = _curve(res_a), _curve(res_f), _curve(res_r)
    # forward part of the chained sweep matches the pure forward sweep
    _assert_same_curve({v: j for v, j in ca.items() if v >= 0.0}, cf)
    # reverse part matches the pure reverse sweep
    _assert_same_curve({v: j for v, j in ca.items() if v <= 0.0}, cr)


def test_reversal_monotone_voltage_path(reversal_spec):
    """Voltage actually reverses direction along the chained sweep."""
    eng = SweepEngine(reversal_spec, solver_kwargs=dict(avalanche=False))
    res = eng.run([SweepSegment(0.0, 0.8, 0.05),
                   SweepSegment(0.8, -10.0, -0.2)])
    v = np.array([p.voltage_v for p in res.points])
    dv = np.diff(v)
    i_peak = int(np.argmax(v))
    assert v[i_peak] == pytest.approx(0.8)
    assert np.all(dv[:i_peak] > 0)          # rising before the peak
    assert np.all(dv[i_peak:] < 0)          # falling after it
    assert v[-1] == pytest.approx(-10.0)


def test_invalid_segment_rejected(reversal_spec):
    """A step whose sign contradicts the segment direction is rejected."""
    eng = SweepEngine(reversal_spec)
    with pytest.raises(ValueError):
        eng.run([SweepSegment(0.0, 1.0, -0.1)])
