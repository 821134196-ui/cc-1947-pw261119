"""Acceptance: batch service fault isolation (坏器件不整批失败)."""
import pytest

from pnjunction import (BatchService, DeviceJob, DeviceSpec, IVStore,
                        SweepSegment)
from pnjunction.device import DeviceSpec as _DS


def _good(device_id: str, na: float = 1e23) -> DeviceJob:
    spec = DeviceSpec(length_m=2e-6, na=na, nd=1e22, n_nodes=800)
    segs = [SweepSegment(0.0, 0.6, 0.1), SweepSegment(0.6, -2.0, -0.2)]
    return DeviceJob(device_id=device_id, spec=spec, segments=segs,
                     solver_kwargs=dict(avalanche=False))


def _invalid(device_id: str) -> DeviceJob:
    # negative doping -> validation error
    spec = DeviceSpec(length_m=2e-6, na=-1e23, nd=1e22, n_nodes=800)
    return DeviceJob(device_id=device_id, spec=spec,
                     segments=[SweepSegment(0.0, 0.5, 0.1)])


def _diverging(device_id: str) -> DeviceJob:
    # absurdly narrow device with huge doping contrast: solver cannot
    # converge; must be contained as a device failure
    spec = DeviceSpec(length_m=1e-9, na=1e30, nd=1e10, n_nodes=50)
    return DeviceJob(device_id=device_id, spec=spec,
                     segments=[SweepSegment(0.0, 5.0, 0.5)],
                     solver_kwargs=dict(max_iter=8))


def test_bad_devices_do_not_fail_batch(tmp_path):
    store = IVStore(str(tmp_path / "batch.db"))
    svc = BatchService(store)
    jobs = [_good("wafer-01"), _invalid("wafer-02"), _diverging("wafer-03"),
            _good("wafer-04", na=2e23)]
    report = svc.run_batch(jobs)

    assert len(report.outcomes) == 4
    by_id = report.by_id()
    # good devices succeeded — including the one AFTER the bad ones
    assert by_id["wafer-01"].status == "ok"
    assert by_id["wafer-04"].status == "ok"
    # bad ones failed individually with reasons
    assert by_id["wafer-02"].status == "invalid"
    assert "na" in by_id["wafer-02"].error
    assert by_id["wafer-03"].status == "failed"
    assert by_id["wafer-03"].error
    # every job produced an outcome, order preserved
    assert [o.device_id for o in report.outcomes] == [j.device_id for j in jobs]
    assert report.ok_count == 2 and report.failed_count == 2

    # good-device points actually landed in the DB
    for good in ("wafer-01", "wafer-04"):
        run_id = by_id[good].run_id
        curve = store.fetch_curve(run_id)
        assert len(curve) == by_id[good].n_points > 5
        assert store.run_status(run_id)["status"] == "ok"
    # failed device run is marked failed in the DB
    assert store.run_status(by_id["wafer-03"].run_id)["status"] == "failed"
    store.close()


def test_unexpected_exception_isolated(tmp_path, monkeypatch):
    """A solver that blows up with an unexpected error still fails only
    that device."""
    import pnjunction.service as svc_mod

    store = IVStore(str(tmp_path / "batch2.db"))
    svc = BatchService(store)

    orig_run_device = svc_mod._run_device

    def poisoned(job, store_, budget, t_budget):
        if job.device_id == "wafer-poison":
            raise RuntimeError("simulated solver crash")
        return orig_run_device(job, store_, budget, t_budget)

    monkeypatch.setattr(svc_mod, "_run_device", poisoned)
    report = svc.run_batch([_good("wafer-05"), _good("wafer-poison"),
                            _good("wafer-06")])
    by_id = report.by_id()
    assert by_id["wafer-05"].status == "ok"
    assert by_id["wafer-poison"].status == "failed"
    assert "simulated solver crash" in by_id["wafer-poison"].error
    assert by_id["wafer-06"].status == "ok"
    store.close()


def test_invalid_segment_list_contained(tmp_path):
    store = IVStore(str(tmp_path / "batch3.db"))
    svc = BatchService(store)
    bad_segments = [SweepSegment(0.0, 1.0, -0.1)]   # step sign contradicts
    job = DeviceJob(device_id="wafer-badseg",
                    spec=DeviceSpec(length_m=2e-6, na=1e23, nd=1e22, n_nodes=400),
                    segments=bad_segments)
    report = svc.run_batch([job, _good("wafer-07")])
    by_id = report.by_id()
    assert by_id["wafer-badseg"].status == "failed"
    assert by_id["wafer-07"].status == "ok"
    store.close()
