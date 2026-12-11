"""Detect where carrier density crosses order-of-magnitude (decade) levels.

For a density profile d(x) we track L(x) = log10(d) and report every
position where L crosses an integer decade, linearly interpolated in
log-space.  These positions mark e.g. depletion edges and transition
regions, and are attached to every bias point of the I-V output.
"""
from __future__ import annotations

import numpy as np

from .models import Crossing

FLOOR_M3 = 1.0  # densities below 1 m^-3 are clamped before taking log10


def find_decade_crossings(x_m: np.ndarray, density_m3: np.ndarray,
                          carrier: str, floor_m3: float = FLOOR_M3
                          ) -> list[Crossing]:
    """All decade crossings of `density_m3` along `x_m`, in x order."""
    x = np.asanyarray(x_m, dtype=np.float64)
    d = np.maximum(np.asanyarray(density_m3, dtype=np.float64), floor_m3)
    logd = np.log10(d)
    lo = np.floor(logd)
    crossings: list[Crossing] = []
    # intervals [i, i+1] where the integer-decade band changes
    idx = np.flatnonzero(lo[:-1] != lo[1:])
    for i in idx:
        a, b = logd[i], logd[i + 1]
        k_lo = int(min(np.floor(a), np.floor(b))) + 1
        k_hi = int(max(np.floor(a), np.floor(b)))
        rising = b > a
        for k in range(k_lo, k_hi + 1):
            if b == a:
                continue
            t = (k - a) / (b - a)
            crossings.append(Crossing(
                carrier=carrier, decade=float(k),
                x_m=float(x[i] + t * (x[i + 1] - x[i])),
                direction="rising" if rising else "falling"))
    return crossings


def carrier_crossings(x_m: np.ndarray, n_m3: np.ndarray, p_m3: np.ndarray
                      ) -> list[Crossing]:
    """Decade crossings for both carrier types."""
    return (find_decade_crossings(x_m, n_m3, "electron")
            + find_decade_crossings(x_m, p_m3, "hole"))
