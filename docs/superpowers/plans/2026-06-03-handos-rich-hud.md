# HandOS Rich Stats HUD Implementation Plan (Phase 2, Plan C)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a Rich terminal stats HUD (Thread 3, ~5fps) showing current mode, last gesture/primitives, tracking state, control, fps, and Kalman jitter — driven from the engine's snapshots without blocking the inference thread.

**Architecture:** A pure `render_stats(snapshot) -> rich.Panel` builds the display from a `Snapshot`. A `StatsHUD` holds the latest snapshot under a lock (`update()` is called from the inference thread) and renders it via `rich.live.Live` in its own loop (`run()` on a daemon thread). The engine's `Snapshot.extras` carries the cursor's jitter so the HUD can show it. `handos start --hud` wires it in. The pure renderer and the latest-snapshot store are unit-tested; the live terminal loop is thin and validated on-device.

**Tech Stack:** `rich` (Live/Panel/Table), `threading`, the Phase 1 engine `Snapshot`.

**Reference spec:** `docs/superpowers/specs/2026-06-03-handos-phase2-observability-design.md` (Plan C). The user chose the spec's Rich stats HUD; the existing `handos/hud.py` (image-preview) stays untouched.

---

## File structure (this plan)

- Modify: `handos/engine.py` — add `residual_px` to `Snapshot.extras`
- Create: `handos/hud_stats.py` — `render_stats`, `StatsHUD`
- Modify: `handos/main.py` — `--hud` flag wiring
- Tests: `tests/test_hud_stats.py`

Gate: this plan's test files plus the full suite green.

---

## Task 1: Snapshot jitter + Rich renderer + StatsHUD

**Files:** Modify `handos/engine.py`; create `handos/hud_stats.py`, `tests/test_hud_stats.py`

- [ ] **Step 1: Add jitter to the snapshot**

In `handos/engine.py`, in `_snapshot()`, add the cursor residual to the `extras`
dict so the HUD can display it. Change the `extras={...}` block to:

```python
            extras={
                "screen_w": self.cursor.screen_size[0],
                "screen_h": self.cursor.screen_size[1],
                "residual_px": self.cursor.last_residual_px,
            },
```

- [ ] **Step 2: Write the failing test**

Create `tests/test_hud_stats.py`:

```python
from __future__ import annotations

import io

from rich.console import Console

from handos.engine import Snapshot
from handos.hud_stats import StatsHUD, render_stats


def _snap(mode="default", primitives=("POINT",), state="TRACKING", fps=29.0):
    return Snapshot(
        landmarks=[object()] * 21, prediction=(1.0, 2.0), primitives=primitives,
        last_action="cursor_control", mode=mode, control="cursor",
        tracking_state=state, fps=fps,
        extras={"residual_px": 2.5, "screen_w": 1440, "screen_h": 900},
    )


def _render_to_str(renderable):
    console = Console(file=io.StringIO(), width=80, force_terminal=False)
    console.print(renderable)
    return console.file.getvalue()


def test_render_stats_includes_key_fields():
    out = _render_to_str(render_stats(_snap()))
    assert "default" in out
    assert "POINT" in out
    assert "TRACKING" in out
    assert "29" in out          # fps
    assert "2.5" in out         # jitter residual_px


def test_render_stats_handles_empty_primitives():
    out = _render_to_str(render_stats(_snap(primitives=())))
    assert "default" in out     # does not raise on empty gesture


def test_stats_hud_stores_latest_snapshot():
    hud = StatsHUD()
    assert hud.latest is None
    a = _snap(mode="default")
    b = _snap(mode="scroll_mode")
    hud.update(a)
    hud.update(b)
    assert hud.latest is b       # keeps only the most recent


def test_stats_hud_render_once_returns_output():
    hud = StatsHUD()
    hud.update(_snap())
    out = _render_to_str(hud.render())   # render() returns the current renderable
    assert "default" in out
```

- [ ] **Step 3: Run to verify it fails**

Run: `python3 -m pytest tests/test_hud_stats.py -q` → FAIL.

- [ ] **Step 4: Write the implementation**

Create `handos/hud_stats.py`:

```python
from __future__ import annotations

import threading
import time

from rich.live import Live
from rich.panel import Panel
from rich.table import Table

from .constants import DEFAULT_HUD_FPS


def render_stats(snapshot) -> Panel:
    table = Table.grid(padding=(0, 2))
    table.add_column(justify="right", style="bold cyan")
    table.add_column()
    gesture = ", ".join(snapshot.primitives) if snapshot.primitives else "-"
    residual = float(snapshot.extras.get("residual_px", 0.0))
    table.add_row("Mode", str(snapshot.mode))
    table.add_row("Gesture", gesture)
    table.add_row("Last action", snapshot.last_action or "-")
    table.add_row("Control", snapshot.control or "-")
    table.add_row("Tracking", str(snapshot.tracking_state))
    table.add_row("FPS", f"{snapshot.fps:.0f}")
    table.add_row("Kalman jitter", f"{residual:.1f} px")
    return Panel(table, title="HandOS", border_style="green")


class StatsHUD:
    """Thread-3 Rich stats HUD. update() is called from the inference thread;
    run() renders the latest snapshot on its own thread at ~5fps."""

    def __init__(self, fps: int = DEFAULT_HUD_FPS) -> None:
        self.fps = int(fps)
        self._latest = None
        self._lock = threading.Lock()
        self._stop = threading.Event()

    @property
    def latest(self):
        with self._lock:
            return self._latest

    def update(self, snapshot) -> None:
        with self._lock:
            self._latest = snapshot

    def render(self):
        snap = self.latest
        if snap is None:
            return Panel("waiting for hand...", title="HandOS", border_style="green")
        return render_stats(snap)

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        period = 1.0 / max(self.fps, 1)
        with Live(self.render(), refresh_per_second=self.fps, transient=True) as live:
            while not self._stop.is_set():
                live.update(self.render())
                time.sleep(period)


__all__ = ["StatsHUD", "render_stats"]
```

Add the constant to `handos/constants.py` (and `__all__`):

```python
DEFAULT_HUD_FPS = 5
```

- [ ] **Step 5: Run to verify it passes**

Run: `python3 -m pytest tests/test_hud_stats.py -q` → PASS (4 tests).

- [ ] **Step 6: Commit**

```bash
git add handos/engine.py handos/hud_stats.py handos/constants.py tests/test_hud_stats.py
git commit -m "feat: add rich stats hud renderer and thread"
```

---

## Task 2: Wire `--hud` into `handos start`

**Files:** Modify `handos/main.py`; Test `tests/test_main.py`

The live loop wiring runs a real terminal; the testable seam is a small helper
`_make_snapshot_sink` that fans a snapshot out to the optional overlay queue and
the optional HUD.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_main.py`:

```python
def test_snapshot_sink_fans_out_to_hud():
    from handos.main import _make_snapshot_sink
    from handos.hud_stats import StatsHUD

    hud = StatsHUD()
    sink = _make_snapshot_sink(hud=hud, overlay_queue=None, last_frame=[None])

    class _Snap:
        fps = 0.0

    snap = _Snap()
    sink(snap)
    assert hud.latest is snap


def test_snapshot_sink_without_consumers_is_noop():
    from handos.main import _make_snapshot_sink

    sink = _make_snapshot_sink(hud=None, overlay_queue=None, last_frame=[None])
    sink(object())  # must not raise
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_main.py -k snapshot_sink -q` → FAIL.

- [ ] **Step 3: Implement the sink and `--hud` wiring**

In `handos/main.py`, add `import queue` is already present. Add the sink helper
(near `_overlay_main`):

```python
def _make_snapshot_sink(*, hud, overlay_queue, last_frame):
    """Fan a snapshot out to the optional Rich HUD and overlay queue."""

    def sink(snapshot) -> None:
        if hud is not None:
            hud.update(snapshot)
        if overlay_queue is not None:
            if overlay_queue.full():
                try:
                    overlay_queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                overlay_queue.put_nowait((snapshot, last_frame[0]))
            except queue.Full:
                pass

    return sink
```

Then update the `start` command to support `--hud`. Add the option:

```python
@click.option("--hud", is_flag=True, help="Show the Rich terminal stats HUD.")
```

(add `hud` to the `start(...)` signature, after `debug`).

Replace the body of `start` so it builds an optional HUD and uses the sink. The
full updated `start` is:

```python
def start(config_path, debug, hud, dry_run, camera_index):
    """Start the camera, gesture, and HID loop."""
    from .pipeline import HandLandmarkerPipeline, PipelineError

    config = _load_config(_resolve_config_path(config_path))
    engine, hid = build_engine(
        config, dry_run=dry_run, traces_path=default_traces_path()
    )
    pipeline = HandLandmarkerPipeline(camera_index=camera_index, target_fps=DEFAULT_TARGET_FPS)

    stats_hud = None
    hud_thread = None
    if hud:
        from .hud_stats import StatsHUD

        stats_hud = StatsHUD()
        hud_thread = threading.Thread(target=stats_hud.run, daemon=True)

    last_frame = [None]
    overlay_queue = queue.Queue(maxsize=1) if debug else None
    sink = _make_snapshot_sink(hud=stats_hud, overlay_queue=overlay_queue, last_frame=last_frame)

    if not debug:
        # No window: inference on the main thread; HUD (if any) on its thread.
        try:
            if hud_thread is not None:
                hud_thread.start()
            _run_live(pipeline, engine, hid, sink, last_frame)
        except (PipelineError, KeyboardInterrupt) as exc:
            click.echo(f"HandOS stopped: {exc}")
        finally:
            if stats_hud is not None:
                stats_hud.stop()
        return

    # macOS requires the OpenCV window on the main thread; inference on a
    # background thread; HUD (if any) on its own thread.
    stop_event = threading.Event()

    def inference():
        try:
            _run_live(pipeline, engine, hid, sink, last_frame, stop_event)
        except PipelineError as exc:
            click.echo(f"HandOS stopped: {exc}")
        finally:
            stop_event.set()

    inference_thread = threading.Thread(target=inference, daemon=True)
    inference_thread.start()
    if hud_thread is not None:
        hud_thread.start()
    try:
        _overlay_main(overlay_queue, stop_event)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        if stats_hud is not None:
            stats_hud.stop()
        inference_thread.join(timeout=1.0)
        click.echo("HandOS stopped.")
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_main.py -q` → PASS.

- [ ] **Step 5: Run the full suite + commit**

Run: `python3 -m pytest -q` → all green.

```bash
git add handos/main.py tests/test_main.py
git commit -m "feat: add rich stats hud to handos start"
```

---

## Done criteria (Plan C)

- [ ] `render_stats(snapshot)` produces a Rich panel with mode, gesture, action, control, tracking, fps, and Kalman jitter; handles empty primitives.
- [ ] `StatsHUD` stores the latest snapshot thread-safely and renders it; `Snapshot.extras` carries `residual_px`.
- [ ] `_make_snapshot_sink` fans snapshots to the HUD and/or overlay queue; tested.
- [ ] `handos start --hud` runs the HUD as a daemon thread (Thread 3) without blocking inference; `--hud` and `--debug` compose.
- [ ] Full suite green.

## On-device validation
- `handos start --hud` → a live Rich panel updates ~5fps with your current mode, gesture, fps, and jitter.
- `handos start --debug --hud` → OpenCV overlay window AND the terminal stats panel, inference never blocked.
