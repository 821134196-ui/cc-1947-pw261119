"""1-D mesh generation: uniform or geometrically refined at the junction."""
from __future__ import annotations

import numpy as np

from .device import DeviceSpec


class Mesh:
    """Node positions plus per-node net doping C = Nd - Na [m^-3]."""

    def __init__(self, x: np.ndarray, doping: np.ndarray):
        self.x = x                      # [N] node positions [m]
        self.doping = doping            # [N] net doping C = Nd - Na [m^-3]

    @property
    def n(self) -> int:
        return self.x.size

    @property
    def h(self) -> np.ndarray:
        """[N-1] cell spacings."""
        return np.diff(self.x)

    def min_spacing_near(self, x0: float, radius: float) -> float:
        mask = np.abs(self.x - x0) <= radius
        if not mask.any():
            return float("inf")
        idx = np.flatnonzero(mask)
        lo, hi = idx.min(), idx.max()
        hs = self.h[max(lo - 1, 0):hi + 1]
        return float(hs.min()) if hs.size else float("inf")


def _geometric_side(length: float, h0: float, hmax: float, ratio: float) -> list[float]:
    """Spacings from the fine (junction) end to the coarse (contact) end.

    Geometric growth h0, h0*ratio, ... capped at hmax, covering `length`.
    The final (coarse-end) cell absorbs the remainder so the sum is exact.
    """
    hs: list[float] = []
    h = h0
    s = 0.0
    while s + h < length:
        hs.append(h)
        s += h
        h = min(h * ratio, hmax)
    rem = length - s
    if hs and rem < 0.2 * hs[-1]:
        hs[-1] += rem                    # tiny sliver: merge into last cell
    elif rem > 0.0:
        hs.append(rem)
    return hs


def _side_count(length: float, h0: float, hmax: float, ratio: float) -> int:
    return len(_geometric_side(length, h0, hmax, ratio))


def build_mesh(spec: DeviceSpec, n_cap: int | None = None) -> Mesh:
    """Build the mesh for a device.  `n_cap` optionally overrides n_nodes
    (used by the memory benchmark that needs an exact node count)."""
    spec.validate()
    n_target = n_cap if n_cap is not None else spec.n_nodes
    xj = spec.junction_m
    L = spec.length_m

    if spec.mesh == "uniform" or n_target <= 3:
        x = np.linspace(0.0, L, n_target)
    else:
        ratio = 1.25
        h0 = spec.junction_spacing_m
        if h0 is None:
            # resolve the narrower of Debye length / depletion width
            h0 = min(spec.debye_length(), spec.depletion_width()) / 25.0
        h0 = min(h0, L / 20.0)
        if spec.max_spacing_m is not None:
            hmax = min(spec.max_spacing_m, L / 2.0)
        elif L / (n_target - 1) <= h0:
            # a uniform mesh already meets the junction resolution
            x = np.linspace(0.0, L, n_target)
            doping = np.where(x < xj, -spec.na, spec.nd)
            return Mesh(x, doping)
        else:
            # bisect hmax so the total node count approaches n_target
            lo, hi = h0, L / 2.0
            for _ in range(60):
                mid = np.sqrt(lo * hi)
                n_mid = (_side_count(xj, h0, mid, ratio)
                         + _side_count(L - xj, h0, mid, ratio) + 1)
                if n_mid > n_target:
                    lo = mid
                else:
                    hi = mid
            hmax = hi
        left = _geometric_side(xj, h0, hmax, ratio)
        right = _geometric_side(L - xj, h0, hmax, ratio)
        xl = xj - np.cumsum(np.asarray(left))[::-1]
        xr = xj + np.cumsum(np.asarray(right))
        x = np.concatenate([xl, [xj], xr])

    assert np.all(np.diff(x) > 0.0), "mesh must be strictly increasing"
    doping = np.where(x < xj, -spec.na, spec.nd)
    return Mesh(x, doping)
