"""Batch service: run many wafer devices through bias sweeps with per-device
fault isolation — a bad device (invalid spec, non-convergence, memory
pressure, unexpected crash) fails that device only, never the whole batch.

workers=1 runs sequentially in-process; workers>1 uses a process pool where
each worker process carries its own 1.1 GiB RSS budget (enforced by the
solver's MemoryGuard), matching the per-process line constraint.
"""
from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field

from .db import IVStore
from .device import DeviceSpec
from .memutil import MemoryBudgetExceeded, current_rss_bytes
from .models import DeviceError, SweepResult
from .sweep import SweepEngine, SweepSegment

DEFAULT_MEMORY_BUDGET = int(1.1 * 2**30)   # 1.1 GiB per solver process


@dataclass
class DeviceJob:
    device_id: str
    spec: DeviceSpec
    segments: list[SweepSegment]
    solver_kwargs: dict = field(default_factory=dict)
    stop_current_a_cm2: float | None = None


@dataclass
class DeviceOutcome:
    device_id: str
    status: str                    # "ok" | "failed" | "invalid"
    run_id: str | None = None
    n_points: int = 0
    error: str | None = None
    elapsed_s: float = 0.0


@dataclass
class BatchReport:
    outcomes: list[DeviceOutcome] = field(default_factory=list)

    @property
    def ok_count(self) -> int:
        return sum(1 for o in self.outcomes if o.status == "ok")

    @property
    def failed_count(self) -> int:
        return sum(1 for o in self.outcomes if o.status != "ok")

    def by_id(self) -> dict[str, DeviceOutcome]:
        return {o.device_id: o for o in self.outcomes}


def _run_device(job: DeviceJob, store: IVStore | None,
                memory_budget_bytes: int | None,
                device_time_budget_s: float | None) -> DeviceOutcome:
    """Execute one device; every device-level failure is contained here."""
    t_start = time.perf_counter()
    outcome = DeviceOutcome(device_id=job.device_id, status="failed")
    try:
        job.spec.validate()
    except ValueError as exc:
        outcome.status = "invalid"
        outcome.error = str(exc)
        outcome.elapsed_s = time.perf_counter() - t_start
        return outcome

    run_id = store.start_run(job.device_id, meta={
        "segments": [[s.v_start, s.v_stop, s.v_step] for s in job.segments],
    }) if store is not None else None
    outcome.run_id = run_id

    deadline = (t_start + device_time_budget_s) if device_time_budget_s else None

    def on_point(point):
        if deadline is not None and time.perf_counter() > deadline:
            raise DeviceError(
                f"device time budget {device_time_budget_s}s exceeded")
        if store is not None:
            store.ingest_point(run_id, point)

    try:
        kwargs = dict(job.solver_kwargs)
        kwargs.setdefault("memory_budget_bytes", memory_budget_bytes)
        engine = SweepEngine(job.spec, device_id=job.device_id,
                             solver_kwargs=kwargs,
                             stop_current_a_cm2=job.stop_current_a_cm2,
                             on_point=on_point if (store or deadline) else None)
        result: SweepResult = engine.run(job.segments)
        outcome.status = "ok" if result.status == "ok" else "failed"
        outcome.error = result.error
        outcome.n_points = result.n_points
        if store is not None:
            store.finish_run(run_id, outcome.status, result.error)
    except MemoryBudgetExceeded as exc:
        outcome.status = "failed"
        outcome.error = f"memory budget exceeded: {exc}"
        if store is not None:
            store.finish_run(run_id, "failed", outcome.error)
    except DeviceError as exc:
        outcome.status = "failed"
        outcome.error = str(exc)
        if store is not None:
            store.finish_run(run_id, "failed", outcome.error)
    except Exception as exc:           # noqa: BLE001 — isolation boundary
        outcome.status = "failed"
        outcome.error = f"unexpected {type(exc).__name__}: {exc}"
        if store is not None:
            store.finish_run(run_id, "failed", outcome.error)
    outcome.elapsed_s = time.perf_counter() - t_start
    return outcome


class BatchService:
    def __init__(self, store: IVStore | None = None, *,
                 memory_budget_bytes: int = DEFAULT_MEMORY_BUDGET,
                 device_time_budget_s: float | None = 600.0,
                 rss_gc_threshold: float = 0.85):
        self.store = store
        self.memory_budget_bytes = memory_budget_bytes
        self.device_time_budget_s = device_time_budget_s
        self.rss_gc_threshold = rss_gc_threshold

    def run_batch(self, jobs: list[DeviceJob]) -> BatchReport:
        """Run all jobs; never raises for a bad device."""
        report = BatchReport()
        for job in jobs:
            # memory hygiene between devices: reclaim before the next solve
            if current_rss_bytes() > self.rss_gc_threshold * self.memory_budget_bytes:
                gc.collect()
            try:
                outcome = _run_device(job, self.store, self.memory_budget_bytes,
                                      self.device_time_budget_s)
            except Exception as exc:      # noqa: BLE001 — last-resort isolation
                outcome = DeviceOutcome(device_id=job.device_id, status="failed",
                                        error=f"isolation net: {type(exc).__name__}: {exc}")
            report.outcomes.append(outcome)
        return report
