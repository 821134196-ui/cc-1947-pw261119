"""Shared fixtures: a moderate reference device."""
import pytest

from pnjunction import DeviceSpec


@pytest.fixture(scope="session")
def ref_spec() -> DeviceSpec:
    """2 um, Na=1e17 / Nd=1e16 cm^-3 — moderate doping, fast to solve."""
    return DeviceSpec(length_m=2e-6, na=1e23, nd=1e22, n_nodes=1200)
