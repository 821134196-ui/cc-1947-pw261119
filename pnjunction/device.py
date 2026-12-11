"""Device specification: abrupt 1-D PN junction, validation, analytical estimates."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .constants import Q, Silicon, DEFAULT_MATERIAL


@dataclass
class DeviceSpec:
    """Abrupt PN junction: p-region [0, xj], n-region [xj, length].

    Densities in m^-3, lengths in m.  The p-side contact (x=0) is the
    grounded anode; the n-side contact (x=length) is the cathode.
    """

    length_m: float
    na: float                       # acceptor density, p-side [m^-3]
    nd: float                       # donor density, n-side [m^-3]
    junction_m: float | None = None  # metallurgical junction; default length/2
    n_nodes: int = 2001              # target node count
    mesh: str = "refined"            # "refined" (geometric at junction) | "uniform"
    junction_spacing_m: float | None = None   # fine spacing at junction
    max_spacing_m: float | None = None        # coarse spacing cap near contacts
    material: Silicon = field(default_factory=lambda: DEFAULT_MATERIAL)

    def __post_init__(self) -> None:
        if self.junction_m is None:
            self.junction_m = self.length_m / 2.0

    # -- validation ------------------------------------------------------

    def validate(self) -> None:
        """Raise ValueError with a clear message for any unphysical field."""
        errs: list[str] = []
        if not math.isfinite(self.length_m) or self.length_m <= 0:
            errs.append(f"length_m must be > 0, got {self.length_m!r}")
        if not math.isfinite(self.na) or self.na <= 0:
            errs.append(f"na must be > 0, got {self.na!r}")
        if not math.isfinite(self.nd) or self.nd <= 0:
            errs.append(f"nd must be > 0, got {self.nd!r}")
        if self.junction_m is None or not (0.0 < self.junction_m < self.length_m):
            errs.append(f"junction_m must lie inside (0, length), got {self.junction_m!r}")
        if not (2 <= self.n_nodes <= 50_000_000):
            errs.append(f"n_nodes out of range: {self.n_nodes!r}")
        if self.mesh not in ("refined", "uniform"):
            errs.append(f"mesh must be 'refined' or 'uniform', got {self.mesh!r}")
        if self.junction_spacing_m is not None and self.junction_spacing_m <= 0:
            errs.append(f"junction_spacing_m must be > 0, got {self.junction_spacing_m!r}")
        if self.max_spacing_m is not None and self.max_spacing_m <= 0:
            errs.append(f"max_spacing_m must be > 0, got {self.max_spacing_m!r}")
        m = self.material
        if not (50.0 < m.temperature < 1500.0):
            errs.append(f"temperature out of range: {m.temperature!r}")
        for name in ("ni", "mu_n", "mu_p", "tau_n", "tau_p", "eps_rel"):
            if getattr(m, name) <= 0:
                errs.append(f"material.{name} must be > 0, got {getattr(m, name)!r}")
        if errs:
            raise ValueError("invalid DeviceSpec: " + "; ".join(errs))

    # -- analytical estimates (used by acceptance tests and meshing) -----

    @property
    def v_bi(self) -> float:
        """Built-in potential [V] (full ionization, non-degenerate)."""
        m = self.material
        return m.vt * math.log(self.na * self.nd / m.ni**2)

    def depletion_width(self, v_diode: float = 0.0) -> float:
        """Depletion-approximation width [m] at diode voltage v_diode."""
        m = self.material
        v = max(self.v_bi - v_diode, 1e-3 * m.vt)
        return math.sqrt(2.0 * m.eps * v / Q * (1.0 / self.na + 1.0 / self.nd))

    def debye_length(self) -> float:
        """Extrinsic Debye length on the more heavily doped side [m]."""
        m = self.material
        return math.sqrt(m.eps * m.vt / (Q * max(self.na, self.nd)))

    def breakdown_voltage_onesided(self, e_crit: float = 4.0e7) -> float:
        """Rough one-sided abrupt-junction breakdown estimate [V].

        BV ~ eps * Ecrit^2 / (2 q N_light);  Ecrit default 4e7 V/m (4e5 V/cm).
        """
        m = self.material
        n_light = min(self.na, self.nd)
        return m.eps * e_crit**2 / (2.0 * Q * n_light)
