# HandOS Telemetry & Benchmark Implementation Plan (Phase 2, Plan A)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Record a structured trace for every dispatched gesture into SQLite at `~/.handos/traces.db`, and add `handos benchmark` to read those traces and print Kalman jitter + dispatch-latency + gesture-count stats.

**Architecture:** A `TraceWriter` (stdlib `sqlite3`) owns the DB schema and append path, injectable for tests. The `InferenceEngine` takes an optional writer and an injectable clock; on each dispatched rule it records `(gesture, confidence, kalman_lag_ms, action_fired, dispatch_latency_ms, timestamp)`. `CursorTracker` exposes the last smoothing residual so the trace carries a real jitter metric. `handos benchmark` reads the DB and prints percentile/jitter stats.

**Tech Stack:** Python 3.12 stdlib `sqlite3` + `statistics`, Click, the Phase 1 engine/cursor.

**Reference spec:** `docs/superpowers/specs/2026-06-03-handos-phase2-observability-design.md`

**Honesty note on fields:** Phase 2 has no classifier, so `confidence` is recorded as `1.0` (a placeholder the Stage-2 classifier will replace with real softmax). `kalman_lag_ms` carries the cursor's last smoothing residual in pixels (a real jitter measure); `dispatch_latency_ms` is the measured wall time from the frame's capture timestamp to dispatch. The benchmark labels each honestly.

---

## File structure (this plan)

- Modify: `handos/constants.py` — traces db path
- Create: `handos/telemetry.py` — `TraceWriter`, `Trace`
- Modify: `handos/cursor.py` — expose `last_residual_px`
- Modify: `handos/engine.py` — optional telemetry writer + clock, emit on dispatch
- Modify: `handos/main.py` — `benchmark` command; wire a real writer into `start`
- Tests: `tests/test_telemetry.py`, `tests/test_cursor.py` (add), `tests/test_engine.py` (add), `tests/test_benchmark.py`

Gate: this plan's test files plus the full suite green.

---

## Task 1: Traces DB path constant + TraceWriter

**Files:** Modify `handos/constants.py`; create `handos/telemetry.py`, `tests/test_telemetry.py`

- [ ] **Step 1: Add the constant**

Append to `handos/constants.py` (add the name to `__all__`):

```python
TRACES_FILENAME = "traces.db"


def default_traces_path() -> Path:
    return default_handos_dir() / TRACES_FILENAME
```

- [ ] **Step 2: Write the failing test**

Create `tests/test_telemetry.py`:

```python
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
```

- [ ] **Step 3: Run to verify it fails**

Run: `python3 -m pytest tests/test_telemetry.py -q` → FAIL.

- [ ] **Step 4: Write the implementation**

Create `handos/telemetry.py`:

```python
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
        self._conn = sqlite3.connect(str(self.path))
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
```

- [ ] **Step 5: Run + commit**

Run: `python3 -m pytest tests/test_telemetry.py -q` → PASS (3 tests).

```bash
git add handos/constants.py handos/telemetry.py tests/test_telemetry.py
git commit -m "feat: add sqlite trace writer"
```

---

## Task 2: Cursor residual + engine telemetry emission

**Files:** Modify `handos/cursor.py`, `handos/engine.py`; Test `tests/test_cursor.py`, `tests/test_engine.py`

- [ ] **Step 1: Write the failing cursor test**

Append to `tests/test_cursor.py`:

```python
def test_cursor_exposes_smoothing_residual():
    hid = MacOSHID(dry_run=True)
    tracker = CursorTracker(
        hid, _identity_affine(1000, 800), screen_size=(1000, 800),
        deadzone_px=0.0, measurement_noise=0.05,
    )
    # Feed a jump; the Kalman lags the raw measurement, so residual > 0.
    tracker.update(_hand((0.2, 0.2)), dt=1 / 30)
    tracker.update(_hand((0.8, 0.8)), dt=1 / 30)
    assert tracker.last_residual_px >= 0.0
    assert isinstance(tracker.last_residual_px, float)
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_cursor.py::test_cursor_exposes_smoothing_residual -q` → FAIL.

- [ ] **Step 3: Implement the residual**

In `handos/cursor.py`, add `self.last_residual_px = 0.0` at the end of `__init__`,
and in `update()` set it from the gap between the raw measurement mapped to
screen and the smoothed screen point. Replace the body of `update()` so that
after computing `screen = self._to_screen(smoothed)` it also computes the raw
mapping. Concretely, change:

```python
        smoothed = self._kalman.update((mx, my), dt)
        screen = self._to_screen(smoothed)
```

to:

```python
        smoothed = self._kalman.update((mx, my), dt)
        screen = self._to_screen(smoothed)
        raw_screen = self._to_screen((mx, my))
        self.last_residual_px = float(
            math.hypot(screen[0] - raw_screen[0], screen[1] - raw_screen[1])
        )
```

(Keep the rest of `update()` unchanged. `math` is already imported.)

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_cursor.py -q` → PASS (all cursor tests).

- [ ] **Step 5: Write the failing engine test**

First ensure `tests/test_engine.py` imports pytest — add `import pytest` near the
top if it is not already there (the new test uses `pytest.approx`). Then append:

```python
def test_engine_emits_trace_on_dispatch():
    from handos.telemetry import Trace

    # Fire-on-hold rule (min hold, no release needed) avoids the debounce-release
    # and hand-lost timing subtleties.
    cfg = parse_config({
        "settings": {"default_mode": "default"},
        "modes": {"default": [
            {"name": "click", "match": "PINCH hold 100ms",
             "action": {"type": "click", "button": "left"}},
        ]},
    })
    hid = MacOSHID(dry_run=True)
    dispatcher = ActionDispatcher(hid, mode=cfg.default_mode)
    traces = []

    class _Writer:
        def record(self, trace):
            traces.append(trace)

    cur = {"frame_ts": 0.0}
    engine = InferenceEngine(
        cfg, dispatcher, hid, screen_size=(1000, 800),
        telemetry=_Writer(), clock=lambda: cur["frame_ts"] + 0.003,
    )
    # Hold pinch well past 100ms (frames at 50ms; debounce activates at frame 1).
    for i in range(8):
        cur["frame_ts"] = i * 0.05
        engine.process(_pinch_hand(), timestamp_s=i * 0.05)
    assert traces, "expected a trace on dispatch"
    assert isinstance(traces[0], Trace)
    assert traces[0].action_fired == "click"
    assert traces[0].gesture == "PINCH"
    assert traces[0].dispatch_latency_ms == pytest.approx(3.0, abs=0.5)
```

- [ ] **Step 6: Run to verify it fails**

Run: `python3 -m pytest tests/test_engine.py::test_engine_emits_trace_on_dispatch -q` → FAIL.

- [ ] **Step 7: Wire telemetry into the engine**

In `handos/engine.py`:

Add `import time` at the top (with the other imports) and `from .telemetry import Trace`.

Extend `InferenceEngine.__init__` signature with two optional params (add to the
end of the keyword-only args):

```python
        telemetry=None,
        clock=time.perf_counter,
```

and store them in `__init__`:

```python
        self.telemetry = telemetry
        self.clock = clock
```

In `process()`, replace the dispatch loop:

```python
        for rule in self.matcher.update(primitives, t_ms):
            if self.dispatcher.dispatch(rule):
                self._last_action = rule.action.type
```

with one that emits a trace on each successful dispatch:

```python
        for rule in self.matcher.update(primitives, t_ms):
            if self.dispatcher.dispatch(rule):
                self._last_action = rule.action.type
                self._emit_trace(rule, timestamp_s)
```

Add the helper method:

```python
    def _emit_trace(self, rule, frame_ts: float) -> None:
        if self.telemetry is None:
            return
        latency_ms = max(0.0, (self.clock() - frame_ts) * 1000.0)
        self.telemetry.record(
            Trace(
                gesture=rule.sequence[-1] if rule.sequence else "",
                confidence=1.0,  # geometry; Stage-2 classifier sets real softmax
                kalman_lag_ms=self.cursor.last_residual_px,
                action_fired=rule.action.type,
                dispatch_latency_ms=latency_ms,
                timestamp=frame_ts,
            )
        )
```

- [ ] **Step 8: Run to verify it passes**

Run: `python3 -m pytest tests/test_engine.py tests/test_cursor.py -q` → PASS.

- [ ] **Step 9: Commit**

```bash
git add handos/cursor.py handos/engine.py tests/test_cursor.py tests/test_engine.py
git commit -m "feat: emit gesture traces from the inference engine"
```

---

## Task 3: `handos benchmark` command

**Files:** Modify `handos/main.py`; create `tests/test_benchmark.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_benchmark.py`:

```python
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
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_benchmark.py -q` → FAIL (no `benchmark` command).

- [ ] **Step 3: Implement the command**

In `handos/main.py`, add imports near the top:

```python
import statistics

from .constants import default_traces_path
from .telemetry import TraceWriter
```

Add the command (after `calibrate`):

```python
def _percentile(values, pct):
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


@main.command()
@click.option("--db", "db_path", type=click.Path(path_type=Path), default=None)
def benchmark(db_path):
    """Print gesture, latency, and Kalman jitter stats from traces.db."""
    path = db_path or default_traces_path()
    rows = TraceWriter.read_all(path)
    if not rows:
        click.echo(f"No traces found at {path}.")
        return

    latencies = [r["dispatch_latency_ms"] for r in rows]
    lags = [r["kalman_lag_ms"] for r in rows]
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["gesture"]] = counts.get(r["gesture"], 0) + 1

    click.echo(f"Traces: {len(rows)}  ({path})")
    click.echo("")
    click.echo("Gesture counts:")
    for gesture, count in sorted(counts.items(), key=lambda kv: -kv[1]):
        click.echo(f"  {gesture or '(none)':<14} {count}")
    click.echo("")
    click.echo("Dispatch latency (ms):")
    click.echo(f"  p50 {_percentile(latencies, 50):.2f}   "
               f"p95 {_percentile(latencies, 95):.2f}   "
               f"max {max(latencies):.2f}")
    click.echo("Kalman jitter (px residual):")
    click.echo(f"  mean {statistics.fmean(lags):.2f}   "
               f"stdev {statistics.pstdev(lags):.2f}")
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_benchmark.py -q` → PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add handos/main.py tests/test_benchmark.py
git commit -m "feat: add benchmark command reading traces.db"
```

---

## Task 4: Wire telemetry into `handos start`

**Files:** Modify `handos/main.py`; Test `tests/test_main.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_main.py`:

```python
def test_build_engine_attaches_telemetry_when_requested(tmp_path):
    from handos.main import build_engine
    from handos.dsl.parser import parse_config

    cfg = parse_config({
        "settings": {"default_mode": "default"},
        "modes": {"default": [
            {"name": "cursor", "match": "POINT", "action": {"type": "cursor_control"}},
        ]},
    })
    db = tmp_path / "traces.db"
    engine, hid = build_engine(cfg, dry_run=True, traces_path=db)
    assert engine.telemetry is not None
    engine.telemetry.close()
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_main.py::test_build_engine_attaches_telemetry_when_requested -q` → FAIL.

- [ ] **Step 3: Add the wiring**

In `handos/main.py`, change `build_engine` to accept an optional `traces_path`
and attach a `TraceWriter`:

```python
def build_engine(config, *, dry_run: bool = False, traces_path=None):
    hid = MacOSHID(dry_run=dry_run)
    dispatcher = ActionDispatcher(hid, mode=config.default_mode)
    screen = get_main_display_size()
    matrix = None
    cal = calibration_path(None)
    if cal.exists():
        matrix = load_calibration(cal)
    telemetry = TraceWriter(traces_path) if traces_path is not None else None
    engine = InferenceEngine(
        config, dispatcher, hid, screen_size=screen, matrix=matrix,
        telemetry=telemetry,
    )
    return engine, hid
```

(Requires `from .calibration import calibration_path, load_calibration` already
imported — it is.)

Then in the `start` command, build the engine with telemetry enabled by default
(traces to `~/.handos/traces.db`). Change the engine construction line in `start`
from `engine, hid = build_engine(config, dry_run=dry_run)` to:

```python
    engine, hid = build_engine(
        config, dry_run=dry_run, traces_path=default_traces_path()
    )
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_main.py -q` → PASS.

- [ ] **Step 5: Run the full suite + commit**

Run: `python3 -m pytest -q` → all green.

```bash
git add handos/main.py tests/test_main.py
git commit -m "feat: enable telemetry in handos start"
```

---

## Done criteria (Plan A)

- [ ] Every dispatched gesture writes a trace row to `~/.handos/traces.db` with the spec's six fields.
- [ ] `CursorTracker.last_residual_px` exposes a real smoothing-residual jitter metric.
- [ ] `handos benchmark` reads traces.db and prints gesture counts, p50/p95/max dispatch latency, and Kalman jitter; handles an empty/missing DB gracefully.
- [ ] Telemetry is injectable (engine tests use a fake writer + fake clock); `start` enables it by default.
- [ ] Full suite green.

## Notes / later plans
- `confidence` is a `1.0` placeholder until the Stage-2 ONNX classifier (Phase 3) supplies real softmax confidence.
- `handos check`, the Rich HUD (Thread 3), and HDF5 recording are Plans B, C, D of Phase 2.
