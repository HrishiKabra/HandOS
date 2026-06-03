from __future__ import annotations

from click.testing import CliRunner

from handos.main import main
from handos.telemetry import Trace, TraceWriter


def _seed(db):
    w = TraceWriter(db)
    for i in range(20):
        w.record(Trace(
            gesture="PINCH" if i % 2 else "POINT",
            confidence=1.0,
            kalman_lag_ms=1.0 + (i % 5),
            action_fired="click" if i % 2 else "cursor_control",
            dispatch_latency_ms=2.0 + (i % 10),
            timestamp=1000.0 + i,
        ))
    w.close()


def test_benchmark_prints_stats(tmp_path):
    db = tmp_path / "traces.db"
    _seed(db)
    result = CliRunner().invoke(main, ["benchmark", "--db", str(db)])
    assert result.exit_code == 0
    assert "PINCH" in result.output
    assert "p50" in result.output or "p95" in result.output
    assert "dispatch" in result.output.lower()


def test_benchmark_handles_empty_db(tmp_path):
    result = CliRunner().invoke(main, ["benchmark", "--db", str(tmp_path / "none.db")])
    assert result.exit_code == 0
    assert "no traces" in result.output.lower()
