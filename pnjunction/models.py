"""Result data model shared by solver, sweep, service and storage layers."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict


@dataclass
class Crossing:
    """One carrier-density decade crossing along the device."""
    carrier: str        # "electron" | "hole"
    decade: float       # log10(density [m^-3]) level that is crossed
    x_m: float          # position [m]
    direction: str      # "rising" | "falling" (density vs +x)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SolveInfo:
    converged: bool
    iterations: int
    residual: float
    message: str = ""


@dataclass
class BiasPoint:
    voltage_v: float
    current_a_cm2: float
    jn_a_cm2: float
    jp_a_cm2: float
    converged: bool
    iterations: int
    solve_time_s: float
    crossings: list[Crossing] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


@dataclass
class SweepResult:
    device_id: str
    status: str                       # "ok" | "failed"
    points: list[BiasPoint] = field(default_factory=list)
    error: str | None = None
    terminated_reason: str = "completed"   # completed | max_current | nonconvergence | error

    @property
    def n_points(self) -> int:
        return len(self.points)

    def voltages(self) -> list[float]:
        return [p.voltage_v for p in self.points]

    def currents(self) -> list[float]:
        return [p.current_a_cm2 for p in self.points]

    def to_dict(self) -> dict:
        return {
            "device_id": self.device_id,
            "status": self.status,
            "error": self.error,
            "terminated_reason": self.terminated_reason,
            "points": [p.to_dict() for p in self.points],
        }

    def to_json(self, **kw) -> str:
        return json.dumps(self.to_dict(), **kw)


class ConvergenceError(RuntimeError):
    """Newton iteration failed to converge for a bias point."""


class DeviceError(RuntimeError):
    """A device-level failure (sweep aborted); batch service isolates these."""
