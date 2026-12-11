"""Unit tests for decade-crossing detection."""
import numpy as np
import pytest

from pnjunction.crossings import find_decade_crossings, carrier_crossings


def test_single_crossing_position():
    x = np.linspace(0.0, 1.0, 1001)
    # log10(d) rises linearly 4 -> 14: decade k crossed at x = (k-4)/10
    d = 10.0 ** (4.0 + 10.0 * x)
    cx = find_decade_crossings(x, d, "electron")
    assert len(cx) == 10                       # decades 5..14
    for c in cx:
        assert c.direction == "rising"
        assert c.x_m == pytest.approx((c.decade - 4.0) / 10.0, abs=2e-3)


def test_falling_direction():
    x = np.linspace(0.0, 1.0, 501)
    d = 10.0 ** (12.5 - 6.0 * x)
    cx = find_decade_crossings(x, d, "hole")
    assert [c.decade for c in cx] == list(range(12, 6, -1))
    assert all(c.direction == "falling" for c in cx)


def test_no_crossing_when_flat():
    x = np.linspace(0.0, 1.0, 100)
    d = np.full_like(x, 1e15)
    assert find_decade_crossings(x, d, "electron") == []


def test_tanh_profile_brackets():
    """A tanh log-profile crossing decades 6..12 at known positions."""
    x = np.linspace(-1.0, 1.0, 20001)
    logd = 9.0 + 3.0 * np.tanh(8.0 * x)
    d = 10.0 ** logd
    cx = find_decade_crossings(x, d, "electron")
    assert [c.decade for c in cx] == [7.0, 8.0, 9.0, 10.0, 11.0]
    for c in cx:
        # exact position: x = atanh((k-9)/3)/8
        x_ref = np.arctanh((c.decade - 9.0) / 3.0) / 8.0
        assert c.x_m == pytest.approx(x_ref, abs=2e-4)


def test_floor_clamps_density():
    x = np.linspace(0.0, 1.0, 11)
    d = np.zeros_like(x)                      # all below floor
    assert find_decade_crossings(x, d, "electron") == []


def test_carrier_crossings_both_types():
    x = np.linspace(0.0, 2.0, 2001)
    n = 10.0 ** (5.0 + 5.0 * x)               # rising
    p = 10.0 ** (15.0 - 5.0 * x)              # falling
    cx = carrier_crossings(x, n, p)
    kinds = {c.carrier for c in cx}
    assert kinds == {"electron", "hole"}
