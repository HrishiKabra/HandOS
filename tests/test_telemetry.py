from __future__ import annotations

from handos.telemetry import Trace, TraceWriter


def _trace(gesture="PINCH", action="click", lat=3.0, lag=1.5, ts=1000.0):
    return Trace(
        gesture=gesture, confidence=1.0, kalman_lag_ms=lag,
        action_fired=action, dispatch_latency_ms=lat, timestamp=ts,
    )


def test_write_and_read_back(tmp_path):
    db = tmp_path / "traces.db"
    writer = TraceWriter(db)
    writer.record(_trace())
    writer.record(_trace(gesture="POINT", action=None, ts=1001.0))
    writer.close()

    rows = TraceWriter.read_all(db)
    assert len(rows) == 2
    assert rows[0]["gesture"] == "PINCH"
    assert rows[0]["action_fired"] == "click"
    assert rows[1]["action_fired"] is None


def test_creates_parent_dir(tmp_path):
    db = tmp_path / "nested" / "traces.db"
    writer = TraceWriter(db)
    writer.record(_trace())
    writer.close()
    assert db.exists()


def test_read_all_empty_when_no_db(tmp_path):
    assert TraceWriter.read_all(tmp_path / "missing.db") == []


def test_record_works_from_another_thread(tmp_path):
    # In --debug mode the writer is created on the main thread but record() runs
    # on the inference thread; this must not raise a SQLite thread error.
    import threading

    db = tmp_path / "traces.db"
    writer = TraceWriter(db)
    error = {}

    def worker():
        try:
            writer.record(_trace())
        except Exception as exc:  # noqa: BLE001
            error["exc"] = exc

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    writer.close()
    assert "exc" not in error
    assert len(TraceWriter.read_all(db)) == 1
