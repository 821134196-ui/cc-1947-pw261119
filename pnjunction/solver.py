"""Coupled-Newton 1-D drift-diffusion solver (Scharfetter-Gumm discretization).

Unknowns per node i:  u = psi/Vt (dimensionless potential),
                      nu = n/n0, rho = p/n0   (densities scaled by n0 = max doping)
interleaved as U[3i], U[3i+1], U[3i+2] so the Jacobian is banded with
half-bandwidth 5.  Assembly is fully vectorized and writes directly into
LAPACK banded storage (11 x 3N), which keeps a 1.2M-unknown problem at
roughly 0.4 GiB — comfortably inside the 1.1 GiB process budget.

Model: Poisson + electron/hole continuity, SRH recombination and
Selberherr impact ionization with the full analytic Jacobian
(d alpha/dE field coupling plus dG/dJ current coupling), so Newton keeps
quadratic convergence through reverse breakdown.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded

from .constants import Q
from .device import DeviceSpec
from .mesh import Mesh, build_mesh
from .memutil import MemoryGuard
from .models import SolveInfo, ConvergenceError

# ---------------------------------------------------------------------------
# Bernoulli function and derivative (numerically stable branches)
# ---------------------------------------------------------------------------

def bernoulli(x: np.ndarray) -> np.ndarray:
    """B(x) = x / (exp(x) - 1), stable for all x."""
    x = np.asanyarray(x, dtype=np.float64)
    out = np.empty(x.shape, dtype=np.float64)
    small = np.abs(x) < 1e-5
    if small.any():
        xs = x[small]
        out[small] = 1.0 - xs / 2.0 + xs * xs / 12.0 - xs**4 / 720.0
    rest = ~small
    if rest.any():
        xr = x[rest]
        with np.errstate(over="ignore", invalid="ignore"):
            direct = xr / np.expm1(np.clip(xr, -45.0, 45.0))
            out[rest] = np.where(xr > 40.0, xr * np.exp(-xr),
                                 np.where(xr < -40.0, -xr, direct))
    return out


def dbernoulli(x: np.ndarray) -> np.ndarray:
    """dB/dx, stable for all x."""
    x = np.asanyarray(x, dtype=np.float64)
    out = np.empty(x.shape, dtype=np.float64)
    small = np.abs(x) < 1e-5
    if small.any():
        xs = x[small]
        out[small] = -0.5 + xs / 6.0 - xs**3 / 180.0
    rest = ~small
    if rest.any():
        xr = np.clip(x[rest], -40.0, 40.0)
        b = bernoulli(xr)
        out[rest] = b * (1.0 - b) / xr - b
    return out


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------

class DDSolver:
    def __init__(self, spec: DeviceSpec, *, avalanche: bool = True, srh: bool = True,
                 max_iter: int = 60, tol_update: float = 1e-8, tol_resid: float = 1e-6,
                 du_max: float = 10.0, memory_budget_bytes: int | None = None,
                 n_cap: int | None = None):
        spec.validate()
        self.spec = spec
        self.mesh: Mesh = build_mesh(spec, n_cap=n_cap)
        self.avalanche = avalanche
        self.srh = srh
        self.max_iter = max_iter
        self.tol_update = tol_update
        self.tol_resid = tol_resid
        self.du_max = du_max
        self.guard = MemoryGuard(memory_budget_bytes)

        m = spec.material
        self.mat = m
        self.vt = m.vt
        self.n0 = max(spec.na, spec.nd)          # density scaling
        self.gamma = m.ni / self.n0              # scaled intrinsic density
        self.lam2 = m.eps * m.vt / (Q * self.n0)  # scaled Debye length^2 [m^2]

        x = self.mesh.x
        self.n = x.size
        self.h = np.diff(x)                       # [N-1]
        self.w = 2.0 / (self.h[:-1] + self.h[1:])  # [N-2] node weights
        self.c = self.mesh.doping / self.n0       # scaled doping [N]

        self.nunk = 3 * self.n
        self._build_slots()

        # equilibrium contact potentials (dimensionless)
        self.ueq_left = float(np.arcsinh(self.c[0] / (2.0 * self.gamma)))
        self.ueq_right = float(np.arcsinh(self.c[-1] / (2.0 * self.gamma)))
        self.U_eq: np.ndarray | None = None

    # -- banded-matrix slot positions (structure is static) ---------------

    def _build_slots(self) -> None:
        n = self.n
        ncol = self.nunk
        ii = np.arange(1, n - 1, dtype=np.int64)

        def pos(rows, cols):
            return ((5 + rows - cols) * ncol + cols).astype(np.int32)

        ru, rn, rp = 3 * ii, 3 * ii + 1, 3 * ii + 2
        self._ii = ii
        self._slots = [
            # 0-4: Poisson row
            pos(ru, 3 * (ii - 1)), pos(ru, 3 * ii), pos(ru, 3 * (ii + 1)),
            pos(ru, 3 * ii + 1), pos(ru, 3 * ii + 2),
            # 5-11: electron-continuity row
            pos(rn, 3 * (ii - 1)), pos(rn, 3 * ii), pos(rn, 3 * (ii + 1)),
            pos(rn, 3 * (ii - 1) + 1), pos(rn, 3 * ii + 1), pos(rn, 3 * (ii + 1) + 1),
            pos(rn, 3 * ii + 2),
            # 12-18: hole-continuity row
            pos(rp, 3 * (ii - 1)), pos(rp, 3 * ii), pos(rp, 3 * (ii + 1)),
            pos(rp, 3 * (ii - 1) + 2), pos(rp, 3 * ii + 2), pos(rp, 3 * (ii + 1) + 2),
            pos(rp, 3 * ii + 1),
            # 19-22: avalanche cross-carrier couplings
            pos(rn, 3 * (ii - 1) + 2), pos(rn, 3 * (ii + 1) + 2),
            pos(rp, 3 * (ii - 1) + 1), pos(rp, 3 * (ii + 1) + 1),
        ]
        self._diag_pos = (5 * ncol + np.arange(ncol, dtype=np.int64)).astype(np.int32)
        self._bc_rows = np.array([0, 1, 2, ncol - 3, ncol - 2, ncol - 1], dtype=np.int64)
        self._bc_pos = (5 * ncol + self._bc_rows).astype(np.int32)  # diagonal of BC rows

    # -- edge quantities ---------------------------------------------------

    def _edge(self, U: np.ndarray) -> dict:
        u = U[0::3]
        nu = U[1::3]
        rho = U[2::3]
        du = u[1:] - u[:-1]                       # [N-1]
        bp = bernoulli(du)
        bm = bernoulli(-du)
        dbp = dbernoulli(du)
        dbm = dbernoulli(-du)
        jn = (nu[1:] * bp - nu[:-1] * bm) / self.h
        jp = (rho[:-1] * bp - rho[1:] * bm) / self.h
        # edge couplings d(jn)/d(u_right) and d(jp)/d(u_right)
        an = (nu[1:] * dbp + nu[:-1] * dbm) / self.h
        ap = (rho[:-1] * dbp + rho[1:] * dbm) / self.h
        d = dict(u=u, nu=nu, rho=rho, du=du, bp=bp, bm=bm,
                 jn=jn, jp=jp, an=an, ap=ap)
        if self.avalanche:
            m = self.mat
            efield = np.abs(du) * self.vt / self.h
            efield = np.maximum(efield, 1.0)      # avoid div-by-zero
            with np.errstate(over="ignore", invalid="ignore"):
                aln = m.av_a_n * np.exp(np.clip(-m.av_b_n / efield, -300.0, 0.0))
                alp = m.av_a_p * np.exp(np.clip(-m.av_b_p / efield, -300.0, 0.0))
            daln = aln * m.av_b_n / efield**2
            dalp = alp * m.av_b_p / efield**2
            r_mu = m.mu_p / m.mu_n
            sjn = np.sign(jn)
            sjp = np.sign(jp)
            # scaled generation at edges: electron eq gets G/(mu_n Vt n0)
            gn = aln * np.abs(jn) + r_mu * alp * np.abs(jp)
            gp = alp * np.abs(jp) + (1.0 / r_mu) * aln * np.abs(jn)
            # d(g)/dE (field coupling)
            dgn = daln * np.abs(jn) + r_mu * dalp * np.abs(jp)
            dgp = dalp * np.abs(jp) + (1.0 / r_mu) * daln * np.abs(jn)
            # current-magnitude couplings d(g)/d|j|
            cfn = aln * sjn                       # electron eq, from jn
            cfp = r_mu * alp * sjp                # electron eq, from jp
            gfn = alp * sjp                       # hole eq, from jp
            gfp = (1.0 / r_mu) * aln * sjn        # hole eq, from jn
            d.update(gn=gn, gp=gp, dgn=dgn, dgp=dgp,
                     cfn=cfn, cfp=cfp, gfn=gfn, gfp=gfp,
                     sgn=np.sign(du), efield=efield)
        return d

    def _srh(self, nu: np.ndarray, rho: np.ndarray) -> tuple:
        """SRH recombination at interior nodes, scaled by mu*Vt*n0."""
        m = self.mat
        g = self.gamma
        num = nu * rho - g * g
        den = m.tau_p * (nu + g) + m.tau_n * (rho + g)
        den = np.maximum(den, 1e-150)      # keep den^2 representable
        dnum_n = rho * den - num * m.tau_p
        dnum_p = nu * den - num * m.tau_n
        den2 = den * den
        rn = num / (den * m.mu_n * self.vt)
        rp = num / (den * m.mu_p * self.vt)
        drn_n = dnum_n / (den2 * m.mu_n * self.vt)
        drn_p = dnum_p / (den2 * m.mu_n * self.vt)
        drp_n = dnum_n / (den2 * m.mu_p * self.vt)
        drp_p = dnum_p / (den2 * m.mu_p * self.vt)
        return rn, rp, drn_n, drn_p, drp_n, drp_p

    # -- full system: residual F, banded Jacobian ab, diagonal -------------

    def _system(self, U: np.ndarray, bc: np.ndarray, want_jac: bool):
        n = self.n
        e = self._edge(U)
        u, nu, rho = e["u"], e["nu"], e["rho"]
        ii = self._ii

        F = np.empty(self.nunk, dtype=np.float64)
        ab = np.zeros((11, self.nunk), dtype=np.float64) if want_jac else None

        # --- interior nodes ---
        wl = self.w * (1.0 / self.h[:-1])         # w_i / h_{i-1}
        wr = self.w * (1.0 / self.h[1:])          # w_i / h_i

        # Poisson residual
        F[3 * ii] = (self.lam2 * (wr * (u[2:] - u[1:-1]) - wl * (u[1:-1] - u[:-2]))
                     + rho[1:-1] - nu[1:-1] + self.c[1:-1])

        # continuity residuals
        jn_l, jn_r = e["jn"][:-1], e["jn"][1:]
        jp_l, jp_r = e["jp"][:-1], e["jp"][1:]
        if self.srh:
            rn, rp, drn_n, drn_p, drp_n, drp_p = self._srh(nu[1:-1], rho[1:-1])
        else:
            z = np.zeros(n - 2)
            rn = rp = drn_n = drn_p = drp_n = drp_p = z
        if self.avalanche:
            g_n = 0.5 * (e["gn"][:-1] + e["gn"][1:])
            g_p = 0.5 * (e["gp"][:-1] + e["gp"][1:])
        else:
            g_n = g_p = 0.0
        F[3 * ii + 1] = self.w * (jn_r - jn_l) - rn + g_n
        F[3 * ii + 2] = self.w * (jp_r - jp_l) + rp - g_p

        # boundary rows
        F[self._bc_rows] = U[self._bc_rows] - bc

        if not want_jac:
            return F, None, None

        af = ab.ravel()
        s = self._slots
        lam2 = self.lam2
        bp, bm = e["bp"], e["bm"]
        bp_l, bm_l = bp[:-1], bm[:-1]
        bp_r, bm_r = bp[1:], bm[1:]
        an_l, an_r = e["an"][:-1], e["an"][1:]
        ap_l, ap_r = e["ap"][:-1], e["ap"][1:]

        if self.avalanche:
            vt_h = self.vt / self.h
            sgn = e["sgn"]
            # H = total d(g)/d(u_right) on an edge (field + current coupling)
            hn = e["cfn"] * e["an"] + e["cfp"] * e["ap"] + e["dgn"] * sgn * vt_h
            hp = e["gfn"] * e["ap"] + e["gfp"] * e["an"] + e["dgp"] * sgn * vt_h
            hn_l, hn_r = hn[:-1], hn[1:]
            hp_l, hp_r = hp[:-1], hp[1:]
            cfn_l, cfn_r = e["cfn"][:-1], e["cfn"][1:]
            cfp_l, cfp_r = e["cfp"][:-1], e["cfp"][1:]
            gfn_l, gfn_r = e["gfn"][:-1], e["gfn"][1:]
            gfp_l, gfp_r = e["gfp"][:-1], e["gfp"][1:]
            inv_hl = 1.0 / self.h[:-1]
            inv_hr = 1.0 / self.h[1:]
        else:
            z = np.zeros(n - 2)
            hn_l = hn_r = hp_l = hp_r = z
            cfn_l = cfn_r = cfp_l = cfp_r = z
            gfn_l = gfn_r = gfp_l = gfp_r = z
            inv_hl = 1.0 / self.h[:-1]
            inv_hr = 1.0 / self.h[1:]

        # Poisson row
        af[s[0]] = lam2 * wl
        af[s[1]] = -lam2 * (wl + wr)
        af[s[2]] = lam2 * wr
        af[s[3]] = -1.0
        af[s[4]] = 1.0
        # electron row: potential columns
        af[s[5]] = self.w * an_l - 0.5 * hn_l
        af[s[6]] = -self.w * (an_r + an_l) + 0.5 * (hn_l - hn_r)
        af[s[7]] = self.w * an_r + 0.5 * hn_r
        # electron row: electron-density columns
        af[s[8]] = wl * bm_l - 0.5 * cfn_l * bm_l * inv_hl
        af[s[9]] = (-wr * bm_r - wl * bp_l - drn_n
                    + 0.5 * (cfn_l * bp_l * inv_hl - cfn_r * bm_r * inv_hr))
        af[s[10]] = wr * bp_r + 0.5 * cfn_r * bp_r * inv_hr
        # electron row: hole-density columns (SRH + avalanche cross-coupling)
        af[s[11]] = -drn_p + 0.5 * (-cfp_l * bm_l * inv_hl + cfp_r * bp_r * inv_hr)
        af[s[19]] = 0.5 * cfp_l * bp_l * inv_hl
        af[s[20]] = -0.5 * cfp_r * bm_r * inv_hr
        # hole row: potential columns
        af[s[12]] = self.w * ap_l + 0.5 * hp_l
        af[s[13]] = -self.w * (ap_r + ap_l) - 0.5 * (hp_l - hp_r)
        af[s[14]] = self.w * ap_r - 0.5 * hp_r
        # hole row: hole-density columns
        af[s[15]] = -wl * bp_l - 0.5 * gfn_l * bp_l * inv_hl
        af[s[16]] = (wr * bp_r + wl * bm_l + drp_p
                     - 0.5 * (-gfn_l * bm_l * inv_hl + gfn_r * bp_r * inv_hr))
        af[s[17]] = -wr * bm_r + 0.5 * gfn_r * bm_r * inv_hr
        # hole row: electron-density columns (SRH + avalanche cross-coupling)
        af[s[18]] = drp_n - 0.5 * (gfp_l * bp_l * inv_hl - gfp_r * bm_r * inv_hr)
        af[s[21]] = 0.5 * gfp_l * bm_l * inv_hl
        af[s[22]] = -0.5 * gfp_r * bp_r * inv_hr
        # boundary rows: identity
        af[self._bc_pos] = 1.0

        diag = af[self._diag_pos].copy()
        return F, ab, diag

    # -- Newton drivers -----------------------------------------------------

    @staticmethod
    def _scaled_resid(F: np.ndarray, diag: np.ndarray) -> float:
        scale = np.maximum(np.abs(diag), 1e-30)
        return float(np.max(np.abs(F) / scale))

    def _newton(self, U: np.ndarray, bc: np.ndarray) -> tuple[np.ndarray, SolveInfo]:
        last_upd = np.inf
        stalls = 0
        res = np.inf
        for it in range(1, self.max_iter + 1):
            self.guard.check()
            F, ab, diag = self._system(U, bc, want_jac=True)
            res = self._scaled_resid(F, diag)
            if res < self.tol_resid and last_upd < self.tol_update:
                return U, SolveInfo(True, it - 1, res)
            try:
                dU = solve_banded((5, 5), ab, -F, overwrite_ab=True,
                                  check_finite=False)
            except Exception as exc:  # singular Jacobian etc.
                raise ConvergenceError(f"linear solve failed at iter {it}: {exc}") from exc
            if not np.all(np.isfinite(dU)):
                raise ConvergenceError(f"non-finite Newton update at iter {it}")
            # damp potential update
            m = float(np.max(np.abs(dU[0::3])))
            if m > self.du_max:
                dU *= self.du_max / m
            # weak line search: only guard against catastrophic residual
            # growth — Newton's residual may legitimately rise transiently
            # before quadratic convergence sets in.
            accepted = None
            for _ in range(9):
                Un = U + dU
                np.maximum(Un[1::3], 1e-300, out=Un[1::3])
                np.maximum(Un[2::3], 1e-300, out=Un[2::3])
                Fn, _, _ = self._system(Un, bc, want_jac=False)
                rn = float(np.max(np.abs(Fn) / np.maximum(np.abs(diag), 1e-30)))
                if rn <= 10.0 * res or rn < self.tol_resid:
                    accepted = Un
                    break
                dU *= 0.5
            if accepted is None:
                stalls += 1
                if stalls >= 6:
                    raise ConvergenceError(
                        f"Newton stalled at iter {it}, scaled residual {res:.3e}")
                Un = U + dU                      # take the small step anyway
                np.maximum(Un[1::3], 1e-300, out=Un[1::3])
                np.maximum(Un[2::3], 1e-300, out=Un[2::3])
                accepted = Un
            U = accepted
            last_upd = float(np.max(np.abs(dU)))
        raise ConvergenceError(
            f"no convergence in {self.max_iter} iterations, scaled residual {res:.3e}")

    # -- public solves -------------------------------------------------------

    def _bc_vector(self, v_diode: float) -> np.ndarray:
        """Dirichlet values for rows [u0, nu0, rho0, uN, nuN, rhoN]."""
        g = self.gamma
        ul = self.ueq_left
        ur = self.ueq_right - v_diode / self.vt   # cathode at -V_diode
        return np.array([ul, g * np.exp(ul), g * np.exp(-ul),
                         ur, g * np.exp(self.ueq_right), g * np.exp(-self.ueq_right)])

    def equilibrium(self) -> tuple[np.ndarray, SolveInfo]:
        """Zero-bias thermal equilibrium: nonlinear Poisson with Boltzmann
        statistics (Newton on the potential only, tridiagonal)."""
        n = self.n
        g = self.gamma
        u = np.arcsinh(self.c / (2.0 * g))        # charge-neutral start
        u[0], u[-1] = self.ueq_left, self.ueq_right
        h = self.h
        wl = self.lam2 * self.w / h[:-1]
        wr = self.lam2 * self.w / h[1:]
        info = SolveInfo(False, 0, np.inf)
        for it in range(1, self.max_iter + 1):
            self.guard.check()
            eu = np.exp(np.clip(u[1:-1], -700, 700))
            F = np.empty(n)
            F[1:-1] = (wr * (u[2:] - u[1:-1]) - wl * (u[1:-1] - u[:-2])
                       + g * (1.0 / eu - eu) + self.c[1:-1])
            F[0] = u[0] - self.ueq_left
            F[-1] = u[-1] - self.ueq_right
            ab = np.zeros((3, n))
            # banded storage: ab[1+i-j, j] = a[i,j]
            ab[0, 2:] = wr                         # a[i, i+1], i = 1..N-2
            ab[1, 1:-1] = -(wl + wr) - g * (eu + 1.0 / eu)
            ab[2, :-2] = wl                        # a[i, i-1], i = 1..N-2
            ab[1, 0] = ab[1, -1] = 1.0
            diag = ab[1].copy()
            res = float(np.max(np.abs(F) / np.maximum(np.abs(diag), 1e-30)))
            if res < self.tol_resid:
                info = SolveInfo(True, it, res)
                break
            du = solve_banded((1, 1), ab, -F, overwrite_ab=True, check_finite=False)
            mstep = float(np.max(np.abs(du)))
            if mstep > self.du_max:
                du *= self.du_max / mstep
            u = u + du
            info = SolveInfo(False, it, res)
        else:
            raise ConvergenceError(
                f"equilibrium: no convergence in {self.max_iter} iters (res {info.residual:.2e})")
        # build full state with Boltzmann densities
        U = np.empty(self.nunk)
        U[0::3] = u
        U[1::3] = g * np.exp(np.clip(u, -700, 700))
        U[2::3] = g * np.exp(np.clip(-u, -700, 700))
        self.U_eq = U
        return U, info

    def solve_bias(self, v_diode: float, u0: np.ndarray | None = None
                   ) -> tuple[np.ndarray, SolveInfo]:
        """Solve at diode voltage v_diode (anode grounded, cathode at -V)."""
        if u0 is None:
            if self.U_eq is None:
                self.equilibrium()
            u0 = self.U_eq
        bc = self._bc_vector(v_diode)
        U = u0.copy()
        U[self._bc_rows] = bc
        return self._newton(U, bc)

    # -- post-processing -----------------------------------------------------

    def densities(self, U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(n, p) carrier densities [m^-3] at nodes."""
        return U[1::3] * self.n0, U[2::3] * self.n0

    def quasi_fermi(self, U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(phi_n, phi_p) quasi-Fermi potentials [V] at nodes."""
        u = U[0::3]
        with np.errstate(divide="ignore"):
            phi_n = (u - np.log(U[1::3] / self.gamma)) * self.vt
            phi_p = (u + np.log(U[2::3] / self.gamma)) * self.vt
        return phi_n, phi_p

    def edge_currents(self, U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(Jn, Jp) current densities [A/m^2] at edges."""
        e = self._edge(U)
        j0 = Q * self.vt * self.n0
        return j0 * self.mat.mu_n * e["jn"], j0 * self.mat.mu_p * e["jp"]

    def terminal_current(self, U: np.ndarray) -> float:
        """Total current density [A/m^2] (mean of edge currents)."""
        jn, jp = self.edge_currents(U)
        jt = jn + jp
        return float(np.mean(jt))

    def edge_field(self, U: np.ndarray) -> np.ndarray:
        """Electric field [V/m] at edges (E = -dpsi/dx)."""
        u = U[0::3]
        return -(u[1:] - u[:-1]) * self.vt / self.h
