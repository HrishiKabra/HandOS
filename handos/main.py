from __future__ import annotations

import queue
import statistics
import threading
from pathlib import Path
from typing import Any, Callable

import click
import yaml

from .calibration import calibration_path, load_calibration
from .constants import (
    CONFIG_FILENAME,
    DEFAULT_TARGET_FPS,
    default_config_path,
    default_traces_path,
)
from .telemetry import TraceWriter
from .dsl.dispatcher import ActionDispatcher
from .dsl.parser import parse_config
from .engine import MultiHandEngine
from .hid.macos import MacOSHID, get_main_display_size


def _load_config(config_path: Path):
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    return parse_config(raw)


def build_engine(config, *, dry_run: bool = False, traces_path=None):
    hid = MacOSHID(dry_run=dry_run)
    dispatcher = ActionDispatcher(hid, mode=config.default_mode)
    screen = get_main_display_size()
    matrix = None
    cal = calibration_path(None)
    if cal.exists():
        matrix = load_calibration(cal)
    telemetry = TraceWriter(traces_path) if traces_path is not None else None
    engine = MultiHandEngine(
        config, dispatcher, hid, screen_size=screen, matrix=matrix,
        telemetry=telemetry,
        cursor_settings=getattr(config, "settings", {}).get("cursor", {}),
        cursor_hand=getattr(config, "settings", {}).get("cursor_hand", "right"),
    )
    return engine, hid


def run_loop(
    pipeline,
    *,
    config=None,
    dry_run: bool = False,
    on_snapshot: Callable[[Any], None] | None = None,
    engine_hid=None,
):
    """Drive the inference loop until the pipeline is exhausted.

    Returns (engine, hid). Used by `handos start` (with a live pipeline) and by
    tests (with a fake pipeline that raises StopIteration to end)."""
    if engine_hid is not None:
        engine, hid = engine_hid
    else:
        _auto_config = config is None
        if _auto_config:
            config = _load_config(_resolve_config_path(None))
        # When auto-building (no explicit engine_hid or config), default to
        # dry_run=True so tests work without Quartz/CGEvent on the host.
        effective_dry_run = dry_run or _auto_config
        engine, hid = build_engine(config, dry_run=effective_dry_run)

    pipeline.start()
    prev_t = None
    fps = 0.0
    try:
        while True:
            try:
                frame, hands, timestamp = pipeline.get_frame()
            except StopIteration:
                break
            if prev_t is not None and timestamp > prev_t:
                fps = 1.0 / (timestamp - prev_t)
            prev_t = timestamp
            snapshot = engine.process(hands, timestamp)
            snapshot.fps = fps
            if on_snapshot is not None:
                on_snapshot(snapshot)
    finally:
        pipeline.stop()
    return engine, hid


def _bundled_config_path() -> Path:
    """Return the bundled default_gestures.yaml shipped with the package."""
    return Path(__file__).parent.parent / "config" / "default_gestures.yaml"


def _resolve_config_path(path):
    if path is not None:
        return Path(path).expanduser()
    user = default_config_path()
    if user.exists():
        return user
    bundled = _bundled_config_path()
    if bundled.exists():
        return bundled
    return user  # will fail at read-time with a clear FileNotFoundError


@click.group()
def main() -> None:
    """HandOS command line interface."""


@main.command()
@click.option("--config", "config_path", type=click.Path(path_type=Path))
@click.option("--debug", is_flag=True, help="Show the OpenCV debug overlay.")
@click.option("--hud", is_flag=True, help="Show the Rich terminal stats HUD.")
@click.option("--dry-run", is_flag=True, help="Do not inject real HID events.")
@click.option("--camera-index", type=int, default=0, show_default=True)
def start(config_path, debug, hud, dry_run, camera_index):
    """Start the camera, gesture, and HID loop."""
    from .pipeline import HandLandmarkerPipeline, PipelineError

    from .config_io import ensure_user_config

    if config_path is None:
        ensure_user_config()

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


def _run_live(pipeline, engine, hid, on_snapshot, last_frame, stop_event=None):
    pipeline.start()
    prev_t = None
    fps = 0.0
    try:
        while stop_event is None or not stop_event.is_set():
            frame, hands, timestamp = pipeline.get_frame()
            last_frame[0] = frame
            if prev_t is not None and timestamp > prev_t:
                fps = 1.0 / (timestamp - prev_t)
            prev_t = timestamp
            snap = engine.process(hands, timestamp)
            snap.fps = fps
            on_snapshot(snap)
    finally:
        pipeline.stop()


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


def _overlay_main(snapshot_queue, stop_event):
    """Drive the OpenCV window on the main thread (macOS HighGUI requirement)."""
    from .overlay import OverlayWindow, draw_overlay

    window = OverlayWindow("HandOS")
    try:
        while not stop_event.is_set():
            try:
                snap, frame = snapshot_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if frame is None:
                continue
            if not window.show(draw_overlay(frame.copy(), snap)):
                stop_event.set()
                break
    finally:
        window.close()


@main.command()
@click.option("--output", type=click.Path(path_type=Path))
def calibrate(output):
    """Run the four-corner affine calibration flow."""
    from .calibration import CalibrationError, run_calibration

    try:
        saved = run_calibration(output=output)
    except CalibrationError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Saved calibration: {saved}")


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


@main.command()
def check():
    """Verify camera, accessibility, screen-recording, and fps readiness."""
    from .check import default_checks, format_results, run_checks

    results = run_checks(default_checks())
    click.echo(format_results(results))


@main.command()
def config():
    """Open the gesture config in your editor (creating it on first run)."""
    from .config_io import default_config_path, ensure_user_config

    path = default_config_path()
    created = ensure_user_config(path)
    if created:
        click.echo(f"Created default config: {path}")
    click.echo(f"Opening {path}")
    click.launch(str(path))


@main.command()
@click.option("--output", type=click.Path(path_type=Path), required=True)
@click.option("--label", default="", help="Gesture label to tag the samples.")
@click.option("--seconds", type=float, default=10.0, show_default=True)
@click.option("--camera-index", type=int, default=0, show_default=True)
def record(output, label, seconds, camera_index):
    """Record landmarks + timestamps from the camera to a recording file."""
    from .pipeline import HandLandmarkerPipeline, PipelineError
    from .recording import record_session, save_recording

    pipeline = HandLandmarkerPipeline(camera_index=camera_index, target_fps=DEFAULT_TARGET_FPS)
    try:
        rec = record_session(pipeline, label=label, max_seconds=seconds)
    except PipelineError as exc:
        raise click.ClickException(str(exc)) from exc
    saved = save_recording(rec, output)
    click.echo(f"Recorded {len(rec)} frames to {saved}")


@main.command()
@click.option("--input", "input_path", type=click.Path(path_type=Path), required=True)
@click.option("--config", "config_path", type=click.Path(path_type=Path))
def replay(input_path, config_path):
    """Replay a recording through the engine (dry-run, no real HID)."""
    from .recording import load_recording, replay_recording

    rec = load_recording(input_path)
    config = _load_config(_resolve_config_path(config_path))
    engine, _hid = build_engine(config, dry_run=True)
    actions: list[str] = []

    def on_snap(snap):
        if snap.last_action:
            actions.append(snap.last_action)

    n = replay_recording(rec, engine, on_snapshot=on_snap)
    click.echo(f"Replayed {n} frames; {len(set(actions))} distinct actions fired.")


if __name__ == "__main__":
    main()


__all__ = ["main", "run_loop", "build_engine"]
