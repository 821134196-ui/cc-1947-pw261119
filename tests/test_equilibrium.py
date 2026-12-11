"""Acceptance: zero-bias thermal equilibrium (零偏热平衡).

At V=0 the device must sit in thermal equilibrium: vanishing currents,
flat Fermi levels, and potential/depletion structure matching the
analytical depletion approximation.
"""
import numpy as np
import pytest

from pnjunction import DDSolver


@pytest.fixture(scope="module")
def eq_state(ref_spec):
    solver = DDSolver(ref_spec)
    U, info = solver.equilibrium()
    return ref_spec, solver, U, info


def test_equilibrium_converges(eq_state):
    _, _, _, info = eq_state
    assert info.converged


def test_zero_current(eq_state):
    """Terminal currents vanish at thermal equilibrium."""
    _, solver, U, _ = eq_state
    jn, jp = solver.edge_currents(U)
    # numerical zero: 12 orders below typical operating currents
    assert np.abs(jn).max() < 1e-2, f"|Jn|max={np.abs(jn).max():.2e} A/m^2"
    assert np.abs(jp).max() < 1e-2, f"|Jp|max={np.abs(jp).max():.2e} A/m^2"
    assert abs(solver.terminal_current(U)) < 1e-2


def test_flat_fermi_levels(eq_state):
    """Quasi-Fermi potentials are constant to sub-microvolt."""
    _, solver, U, _ = eq_state
    phi_n, phi_p = solver.quasi_fermi(U)
    assert phi_n.max() - phi_n.min() < 1e-6
    assert phi_p.max() - phi_p.min() < 1e-6


def test_builtin_potential(eq_state):
    """Contact potential difference matches Vt*ln(Na*Nd/ni^2)."""
    spec, solver, U, _ = eq_state
    u = U[0::3]
    vbi_num = (u[-1] - u[0]) * solver.vt
    assert vbi_num == pytest.approx(spec.v_bi, rel=2e-2)


def test_depletion_width(eq_state):
    """Depletion width within 15% of the analytical approximation."""
    spec, solver, U, _ = eq_state
    n, p = solver.densities(U)
    x = solver.mesh.x
    xj = spec.junction_m
    # depletion edges: majority density crosses 50% of doping
    in_n = np.flatnonzero((x > xj) & (n > 0.5 * spec.nd))[0]
    in_p = np.flatnonzero((x < xj) & (p > 0.5 * spec.na))[-1]
    w_num = x[in_n] - x[in_p]
    w_ref = spec.depletion_width()
    assert 0.85 < w_num / w_ref < 1.15, f"W={w_num:.3e} m vs analytic {w_ref:.3e} m"


def test_charge_neutrality_in_bulk(eq_state):
    """Deep in each neutral region the net charge density vanishes."""
    spec, solver, U, _ = eq_state
    n, p = solver.densities(U)
    x = solver.mesh.x
    ni = spec.material.ni
    left = n[x < 0.2 * spec.length_m]
    right = p[x > 0.8 * spec.length_m]
    np.testing.assert_allclose(left, ni**2 / spec.na, rtol=1e-2)
    np.testing.assert_allclose(right, ni**2 / spec.nd, rtol=1e-2)
