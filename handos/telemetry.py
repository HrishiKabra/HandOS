from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from .constants import default_traces_path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    gesture TEXT,
    confidence REAL,
    kalman_lag_ms REAL,
    action_fired TEXT,
    dispatch_latency_ms REAL,
    timestamp REAL
)
"""


@dataclass(frozen=True)
class Trace:
    gesture: str
    confidence: float
    kalman_lag_ms: float
    action_fired: str | None
    dispatch_latency_ms: float
    timestamp: float


class TraceWriter:
    """Appends gesture-event traces to a SQLite database."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_traces_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # In --debug mode the writer is created on the main thread but record()
        # is called from the inference thread; allow cross-thread use (record()
        # is only ever invoked from one thread, so this stays safe).
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute(_SCHEMA)
        self._conn.commit()

    def record(self, trace: Trace) -> None:
        self._conn.execute(
            "INSERT INTO traces (gesture, confidence, kalman_lag_ms, "
            "action_fired, dispatch_latency_ms, timestamp) VALUES (?,?,?,?,?,?)",
            (
                trace.gesture,
                float(trace.confidence),
                float(trace.kalman_lag_ms),
                trace.action_fired,
                float(trace.dispatch_latency_ms),
                float(trace.timestamp),
            ),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    @staticmethod
    def read_all(path: str | Path) -> list[dict]:
        path = Path(path)
        if not path.exists():
            return []
        conn = sqlite3.connect(str(path))
        conn.row_factory = sqlite3.Row
        try:
            cur = conn.execute(
                "SELECT gesture, confidence, kalman_lag_ms, action_fired, "
                "dispatch_latency_ms, timestamp FROM traces ORDER BY id"
            )
            return [dict(row) for row in cur.fetchall()]
        finally:
            conn.close()


__all__ = ["Trace", "TraceWriter"]
