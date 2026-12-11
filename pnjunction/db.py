"""SQLite storage for I-V sweep points.

Single-point ingestion commits its own transaction so every accepted point
is durable; WAL mode + synchronous=NORMAL keeps the p99 ingest latency in
the low-millisecond range (acceptance budget: p99 < 12 ms).
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid

from .models import BiasPoint

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id      TEXT PRIMARY KEY,
    device_id   TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'running',
    error       TEXT,
    meta_json   TEXT,
    created_at  REAL NOT NULL,
    finished_at REAL
);
CREATE TABLE IF NOT EXISTS iv_points (
    id             INTEGER PRIMARY KEY,
    run_id         TEXT NOT NULL REFERENCES runs(run_id),
    seq            INTEGER NOT NULL,
    voltage_v      REAL NOT NULL,
    current_a_cm2  REAL NOT NULL,
    jn_a_cm2       REAL,
    jp_a_cm2       REAL,
    converged      INTEGER NOT NULL,
    iterations     INTEGER,
    solve_time_s   REAL,
    crossings_json TEXT,
    created_at     REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_iv_points_run ON iv_points(run_id, seq);
"""


class IVStore:
    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA temp_store=MEMORY")
        self._conn.executescript(_SCHEMA)
        self._insert_sql = (
            "INSERT INTO iv_points (run_id, seq, voltage_v, current_a_cm2,"
            " jn_a_cm2, jp_a_cm2, converged, iterations, solve_time_s,"
            " crossings_json, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)")
        self._seq: dict[str, int] = {}

    # -- runs ---------------------------------------------------------------

    def start_run(self, device_id: str, meta: dict | None = None) -> str:
        run_id = uuid.uuid4().hex[:16]
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO runs (run_id, device_id, status, meta_json, created_at)"
                " VALUES (?,?,?,?,?)",
                (run_id, device_id, "running",
                 json.dumps(meta or {}), time.time()))
        self._seq[run_id] = 0
        return run_id

    def finish_run(self, run_id: str, status: str, error: str | None = None) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE runs SET status=?, error=?, finished_at=? WHERE run_id=?",
                (status, error, time.time(), run_id))

    # -- point ingestion ------------------------------------------------------

    def ingest_point(self, run_id: str, point: BiasPoint) -> float:
        """Insert one bias point in its own transaction; returns latency [s]."""
        seq = self._seq.get(run_id, 0)
        row = (run_id, seq, point.voltage_v, point.current_a_cm2,
               point.jn_a_cm2, point.jp_a_cm2, int(point.converged),
               point.iterations, point.solve_time_s,
               json.dumps([c.to_dict() for c in point.crossings]),
               time.time())
        t0 = time.perf_counter()
        with self._lock, self._conn:          # commit on exit
            self._conn.execute(self._insert_sql, row)
        dt = time.perf_counter() - t0
        self._seq[run_id] = seq + 1
        return dt

    def ingest_points(self, run_id: str, points: list[BiasPoint]) -> None:
        """Bulk insert in a single transaction (backfill / replay)."""
        rows = []
        for p in points:
            seq = self._seq.get(run_id, 0)
            rows.append((run_id, seq, p.voltage_v, p.current_a_cm2,
                         p.jn_a_cm2, p.jp_a_cm2, int(p.converged),
                         p.iterations, p.solve_time_s,
                         json.dumps([c.to_dict() for c in p.crossings]),
                         time.time()))
            self._seq[run_id] = seq + 1
        with self._lock, self._conn:
            self._conn.executemany(self._insert_sql, rows)

    # -- queries ----------------------------------------------------------------

    def fetch_curve(self, run_id: str) -> list[dict]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT seq, voltage_v, current_a_cm2, jn_a_cm2, jp_a_cm2,"
                " converged, iterations, solve_time_s, crossings_json"
                " FROM iv_points WHERE run_id=? ORDER BY seq", (run_id,))
            cols = [c[0] for c in cur.description]
            out = []
            for r in cur.fetchall():
                d = dict(zip(cols, r))
                d["crossings"] = json.loads(d.pop("crossings_json") or "[]")
                out.append(d)
            return out

    def run_status(self, run_id: str) -> dict | None:
        with self._lock:
            cur = self._conn.execute(
                "SELECT run_id, device_id, status, error, created_at, finished_at"
                " FROM runs WHERE run_id=?", (run_id,))
            r = cur.fetchone()
            if r is None:
                return None
            return dict(zip(["run_id", "device_id", "status", "error",
                             "created_at", "finished_at"], r))

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "IVStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
