"""Bias-sweep engine: continuation, adaptive sub-stepping, direction reversal.

A sweep is a list of segments (v_start -> v_stop with a nominal step).
Segments may chain in any direction — e.g. 0 -> +0.8 V -> -25 V reverses
the sweep direction mid-run.  The last converged state is always used as
the initial guess (continuation), and on Newton failure the step is halved
until a minimum step, after which the device is marked failed (the batch
service then isolates that failure from the rest of the lot).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .crossings import carrier_crossings
from .device import DeviceSpec
from .models import BiasPoint, ConvergenceError, DeviceError, SweepResult
from .solver import DDSolver


@dataclass
class SweepSegment:
    v_start: float
    v_stop: float
    v_step: float          # nominal step; sign must match (v_stop - v_start)

    def validate(self) -> None:
        dv = self.v_stop - self.v_start
        if dv == 0.0:
            raise ValueError(f"degenerate segment {self.v_start} -> {self.v_stop}")
        if self.v_step == 0.0 or np.sign(self.v_step) != np.sign(dv):
            raise ValueError(
                f"step {self.v_step} inconsistent with direction "
                f"{self.v_start} -> {self.v_stop}")


class SweepEngine:
    def __init__(self, spec: DeviceSpec, *, device_id: str = "device",
                 solver_kwargs: dict | None = None,
                 min_step_v: float = 1e-3,
                 stop_current_a_cm2: float | None = None,
                 breakdown_current_a_cm2: float | None = None,
                 breakdown_rise_decades: float = 3.0,
                 on_point=None):
        self.spec = spec
        self.device_id = device_id
        self.solver = DDSolver(spec, **(solver_kwargs or {}))
        self.min_step_v = min_step_v
        self.stop_current_a_cm2 = stop_current_a_cm2
        # Breakdown detection (voltage-controlled continuation cannot pass
        # the breakdown voltage: dV/dJ -> 0 and Newton stops converging).
        # Terminate as 'breakdown' when either
        #   * |J| at the last converged point >= breakdown_current_a_cm2, or
        #   * the current has risen >= breakdown_rise_decades above the
        #     leakage plateau when continuation fails at the minimum step.
        self.breakdown_current_a_cm2 = breakdown_current_a_cm2
        self.breakdown_rise_decades = breakdown_rise_decades
        self.on_point = on_point          # callback(BiasPoint) e.g. DB ingest

    # -- helpers -----------------------------------------------------------

    def _make_point(self, voltage: float, U, info, solve_s: float) -> BiasPoint:
        jn, jp = self.solver.edge_currents(U)
        jt = jn + jp
        n_m3, p_m3 = self.solver.densities(U)
        crossings = carrier_crossings(self.solver.mesh.x, n_m3, p_m3)
        return BiasPoint(
            voltage_v=float(voltage),
            current_a_cm2=float(np.mean(jt)) / 1e4,
            jn_a_cm2=float(np.mean(jn)) / 1e4,
            jp_a_cm2=float(np.mean(jp)) / 1e4,
            converged=info.converged,
            iterations=info.iterations,
            solve_time_s=solve_s,
            crossings=crossings)

    @staticmethod
    def _current_rise_decades(points: list[BiasPoint]) -> float:
        """log10 rise of |J| from the leakage plateau (median of all but
        the last few points) to the last converged point."""
        if len(points) < 6:
            return 0.0
        j = np.abs([p.current_a_cm2 for p in points])
        ref = max(float(np.median(j[:-5])), 1e-30)
        return float(np.log10(max(j[-1], 1e-300) / ref))

    def _emit(self, result: SweepResult, point: BiasPoint) -> None:
        result.points.append(point)
        if self.on_point is not None:
            self.on_point(point)

    # -- main entry ----------------------------------------------------------

    def run(self, segments: list[SweepSegment]) -> SweepResult:
        for seg in segments:
            seg.validate()
        result = SweepResult(device_id=self.device_id, status="ok")
        try:
            t0 = time.perf_counter()
            U, info = self.solver.equilibrium()
            eq_s = time.perf_counter() - t0
        except (ConvergenceError, DeviceError) as exc:
            result.status = "failed"
            result.error = f"equilibrium failed: {exc}"
            result.terminated_reason = "nonconvergence"
            return result

        v0 = segments[0].v_start
        if abs(v0) < 1e-15:
            self._emit(result, self._make_point(0.0, U, info, eq_s))
        else:
            try:
                t0 = time.perf_counter()
                U, info = self.solver.solve_bias(v0, U)
                self._emit(result, self._make_point(v0, U, info,
                                                    time.perf_counter() - t0))
            except ConvergenceError as exc:
                result.status = "failed"
                result.error = f"start point {v0} V failed: {exc}"
                result.terminated_reason = "nonconvergence"
                return result

        for seg in segments:
            direction = np.sign(seg.v_stop - seg.v_start)
            step = abs(seg.v_step) * direction
            v = seg.v_start
            while (seg.v_stop - v) * direction > 1e-15:
                v_next = v + step
                if (v_next - seg.v_stop) * direction > 0:
                    v_next = seg.v_stop
                try:
                    t0 = time.perf_counter()
                    U, info = self.solver.solve_bias(v_next, U)
                    solve_s = time.perf_counter() - t0
                except ConvergenceError:
                    if (self.breakdown_current_a_cm2 is not None
                            and result.points
                            and abs(result.points[-1].current_a_cm2)
                            >= self.breakdown_current_a_cm2):
                        result.terminated_reason = "breakdown"
                        return result
                    if abs(step) / 2.0 < self.min_step_v:
                        if (self._current_rise_decades(result.points)
                                >= self.breakdown_rise_decades):
                            result.terminated_reason = "breakdown"
                            return result
                        result.status = "failed"
                        result.error = (f"no convergence at {v_next:.4f} V "
                                        f"(min step {self.min_step_v} V reached)")
                        result.terminated_reason = "nonconvergence"
                        return result
                    step /= 2.0
                    continue
                point = self._make_point(v_next, U, info, solve_s)
                self._emit(result, point)
                v = v_next
                # let the step recover towards the nominal segment step
                if abs(step) < abs(seg.v_step):
                    step = np.sign(step) * min(abs(step) * 1.6, abs(seg.v_step))
                if (self.stop_current_a_cm2 is not None
                        and abs(point.current_a_cm2) >= self.stop_current_a_cm2):
                    result.terminated_reason = "max_current"
                    return result
        return result
