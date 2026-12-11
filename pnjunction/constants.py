"""Physical constants and silicon material parameters (SI units throughout)."""
from __future__ import annotations

from dataclasses import dataclass

Q = 1.602176634e-19        # elementary charge [C]
KB = 1.380649e-23          # Boltzmann constant [J/K]
EPS0 = 8.8541878128e-12    # vacuum permittivity [F/m]


@dataclass(frozen=True)
class Silicon:
    """Silicon material parameters at a given lattice temperature.

    Densities in [m^-3], mobilities in [m^2/Vs], lifetimes in [s],
    avalanche coefficients in [1/m] and [V/m] (Selberherr, Si @ 300 K).
    """

    temperature: float = 300.0
    eps_rel: float = 11.7
    ni: float = 1.0e16        # intrinsic carrier density [m^-3]  (= 1e10 cm^-3)
    mu_n: float = 0.135       # electron mobility [m^2/Vs]        (= 1350 cm^2/Vs)
    mu_p: float = 0.048       # hole mobility [m^2/Vs]            (= 480 cm^2/Vs)
    tau_n: float = 1.0e-6     # SRH electron lifetime [s]
    tau_p: float = 1.0e-6     # SRH hole lifetime [s]
    # impact-ionization coefficients: alpha = a * exp(-b / E)
    av_a_n: float = 7.03e7    # [1/m]   (7.03e5 cm^-1)
    av_b_n: float = 1.231e8   # [V/m]   (1.231e6 V/cm)
    av_a_p: float = 1.582e8   # [1/m]
    av_b_p: float = 2.036e8   # [V/m]

    @property
    def vt(self) -> float:
        """Thermal voltage [V]."""
        return KB * self.temperature / Q

    @property
    def eps(self) -> float:
        """Permittivity [F/m]."""
        return self.eps_rel * EPS0


DEFAULT_MATERIAL = Silicon()
