"""Acceptance: extremely narrow depletion region (极窄耗尽区).

At 5e19 cm^-3 symmetric doping the depletion width is ~8 nm.  The mesh
must resolve it, the solver must converge, and the decade-crossing
annotation must still localize the transition region.
"""
import numpy as np
import pytest

from pnjunction import DDSolver, DeviceSpec
from pnjunction.crossings import carrier_crossings


@pytest.fixture(scope="module")
def narrow_state():
    spec = DeviceSpec(length_m=4e-6, na=5e25, nd=5e25, n_nodes=3000)
    solver = DDSolver(spec)
    U, info = solver.equilibrium()
    return spec, solver, U, info


def test_converges(narrow_state):
    _, _, _, info = narrow_state
    assert info.converged


def test_mesh_resolves_junction(narrow_state):
    """Junction spacing <= W/20 so the ~8 nm depletion region is resolved."""
    spec, solver, _, _ = narrow_state
    h_min = solver.mesh.min_spacing_near(spec.junction_m, 5e-8)
    assert h_min <= spec.depletion_width() / 20.0


def test_builtin_potential(narrow_state):
    spec, solver, U, _ = narrow_state
    vbi_num = (U[0::3][-1] - U[0::3][0]) * solver.vt
    assert vbi_num == pytest.approx(spec.v_bi, rel=3e-2)


def test_depletion_width(narrow_state):
    spec, solver, U, _ = narrow_state
    n, p = solver.densities(U)
    x = solver.mesh.x
    xj = spec.junction_m
    in_n = np.flatnonzero((x > xj) & (n > 0.5 * spec.nd))[0]
    in_p = np.flatnonzero((x < xj) & (p > 0.5 * spec.na))[-1]
    w_num = x[in_n] - x[in_p]
    assert 0.75 < w_num / spec.depletion_width() < 1.25


def test_crossings_localize_transition(narrow_state):
    """Decade crossings cluster at the junction, bracketing the depletion
    transition region."""
    spec, solver, U, _ = narrow_state
    n, p = solver.densities(U)
    crossings = carrier_crossings(solver.mesh.x, n, p)
    assert crossings, "no crossings found"
    xj = spec.junction_m
    w = spec.depletion_width()
    near = [c for c in crossings if abs(c.x_m - xj) < 3.0 * w]
    assert len(near) >= 10, f"only {len(near)} crossings near junction"
    # both carrier types contribute, on their respective sides
    e_side = [c for c in near if c.carrier == "electron"]
    h_side = [c for c in near if c.carrier == "hole"]
    assert e_side and h_side
    assert all(c.x_m < xj + 3 * w for c in e_side)
    assert all(c.x_m > xj - 3 * w for c in h_side)


def test_biased_narrow_junction(narrow_state):
    """Forward and reverse sweeps converge on the narrow device (the sweep
    engine's adaptive sub-stepping handles the stiff continuation)."""
    from pnjunction import SweepEngine, SweepSegment
    spec, _, _, _ = narrow_state
    eng = SweepEngine(spec, solver_kwargs=dict(avalanche=False))
    res = eng.run([SweepSegment(0.0, 0.6, 0.05),
                   SweepSegment(0.6, -2.0, -0.1)])
    assert res.status == "ok", res.error
    assert all(p.converged for p in res.points)
    j_at = {round(p.voltage_v, 6): p.current_a_cm2 for p in res.points}
    jf = j_at[0.6]
    jr = j_at[-2.0]
    # forward conducts, reverse blocks; the reverse current (~1e-15 A/cm^2
    # physically) sits below the solver noise floor, so assert blocking and
    # rectification rather than the sign of the noise.
    assert jf > 0.0
    assert abs(jr) < 1e-6
    assert abs(jf) / max(abs(jr), 1e-30) > 1e2
