from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import click
import yaml

from .calibration import (
    CalibrationError,
    calibration_path,
    load_calibration,
    run_calibration,
)
from .constants import (
    CONFIG_FILENAME,
    DEFAULT_CURSOR_DEAD_ZONE,
    DEFAULT_CURSOR_MEASUREMENT_NOISE,
    DEFAULT_CURSOR_PROCESS_NOISE,
    DEFAULT_CURSOR_SPEED,
    DEFAULT_TARGET_FPS,
    default_config_path,
)
from .cursor import CursorTracker
from .hid_device import HIDDeviceError, VirtualHIDDevice
from .hud import HUDOverlay
from .pipeline import HandPipeline, PipelineError
from .runtime import GestureConfigError, GestureRuntime, GestureRule


def resolve_config_path(path: str | Path | None = None) -> Path:
    if path is not None:
        return Path(path).expanduser()

    local_config = Path.cwd() / CONFIG_FILENAME
    if local_config.exists():
        return local_config

    return default_config_path()


@click.group()
def main() -> None:
    """HandOS command line interface."""


@main.command()
@click.option("--config", "config_path", type=click.Path(path_type=Path))
@click.option("--dry-run", is_flag=True, help="Record HID reports without OS output.")
@click.option("--camera-index", type=int, default=0, show_default=True)
@click.option("--no-hud", is_flag=True, help="Run without the status HUD.")
def start(
    config_path: Path | None,
    dry_run: bool,
    camera_index: int,
    no_hud: bool,
) -> None:
    """Start the HandOS camera, gesture, cursor, and HID loop."""

    resolved_config = resolve_config_path(config_path)
    settings = _load_settings(resolved_config)
    hid = VirtualHIDDevice(dry_run=dry_run)
    runtime = GestureRuntime(str(resolved_config), hid)
    pipeline = HandPipeline(
        camera_index=camera_index,
        target_fps=_int_setting(settings, "target_fps", DEFAULT_TARGET_FPS),
    )
    hud = None if no_hud else HUDOverlay()

    try:
        hid.open()
        runtime.load_config()
        tracker = _build_cursor_tracker(hid, settings, runtime)
        pipeline.start()

        if hud is not None:
            try:
                hud.start()
            except Exception as exc:
                click.echo(f"HUD disabled: {exc}", err=True)
                hud = None

        config_mtime = _config_mtime(resolved_config)
        last_config_check = 0.0
        previous_timestamp: float | None = None
        fps = 0.0
        while True:
            frame, landmarks, timestamp = pipeline.get_frame()
            if timestamp - last_config_check >= 1.0:
                last_config_check = timestamp
                try:
                    config_mtime, runtime, tracker = _reload_if_config_changed(
                        resolved_config,
                        config_mtime,
                        runtime,
                        hid,
                        tracker,
                    )
                except (GestureConfigError, click.ClickException, ValueError) as exc:
                    click.echo(f"Config reload failed: {exc}", err=True)

            if previous_timestamp is not None and timestamp > previous_timestamp:
                fps = 1.0 / (timestamp - previous_timestamp)
            previous_timestamp = timestamp

            if landmarks is None:
                runtime.process_tracking_lost(timestamp)
                tracker.reset()
            else:
                runtime.process_frame(landmarks, timestamp)
                if tracker.cursor_landmark != runtime.cursor_landmark:
                    tracker.set_cursor_landmark(runtime.cursor_landmark)
                tracker.set_active(runtime.active)
                tracker.update(landmarks, timestamp)

            if hud is not None:
                hud.update(
                    mode=runtime.get_current_mode(),
                    active=runtime.active,
                    last_gesture=runtime.last_fired_gesture,
                    fps=fps,
                    frame=frame,
                    landmarks=landmarks,
                )
    except KeyboardInterrupt:
        click.echo("HandOS stopped.")
    except (CalibrationError, GestureConfigError, HIDDeviceError, OSError, PipelineError) as exc:
        raise click.ClickException(str(exc)) from exc
    finally:
        pipeline.stop()
        if hud is not None:
            hud.stop()
        hid.close()


@main.command()
@click.option("--output", type=click.Path(path_type=Path))
def calibrate(output: Path | None) -> None:
    """Run the first-time perspective calibration flow."""

    try:
        saved_path = run_calibration(output=output)
    except CalibrationError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Saved calibration: {saved_path}")


@main.command(
    context_settings={
        "allow_extra_args": True,
        "ignore_unknown_options": True,
    },
)
@click.argument("args", nargs=-1, type=click.UNPROCESSED)
@click.pass_context
def benchmark(ctx: click.Context, args: tuple[str, ...]) -> None:
    """Delegate to kalman_benchmark.py."""

    import kalman_benchmark

    ctx.exit(kalman_benchmark.main(list(args)))


@main.command()
@click.option("--config", "config_path", type=click.Path(path_type=Path))
def validate(config_path: Path | None) -> None:
    """Parse a config file and print the gesture table."""

    resolved_config = resolve_config_path(config_path)
    hid = VirtualHIDDevice(dry_run=True)
    runtime = GestureRuntime(str(resolved_config), hid)
    try:
        runtime.load_config()
    except (GestureConfigError, OSError, yaml.YAMLError) as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(f"Config: {resolved_config}")
    click.echo(f"Default mode: {runtime.get_current_mode()}")
    click.echo(f"Active: {'yes' if runtime.active else 'no'}")
    click.echo("")
    _print_gesture_table(runtime.rules)


@main.command()
@click.option("--gesture", required=True, help="Gesture name to attach to samples.")
@click.option("--samples", type=int, default=30, show_default=True)
@click.option("--output", type=click.Path(path_type=Path))
@click.option("--camera-index", type=int, default=0, show_default=True)
def record(
    gesture: str,
    samples: int,
    output: Path | None,
    camera_index: int,
) -> None:
    """Record landmark samples from the camera pipeline for debugging."""

    if samples <= 0:
        raise click.ClickException("--samples must be positive")

    output_path = output or Path(f"{gesture}_samples.json")
    records: list[dict[str, Any]] = []
    pipeline = HandPipeline(camera_index=camera_index)
    try:
        pipeline.start()
        while len(records) < samples:
            _frame, landmarks, timestamp = pipeline.get_frame()
            if landmarks is None:
                continue
            records.append(
                {
                    "timestamp": timestamp,
                    "landmarks": [_landmark_to_dict(point) for point in landmarks],
                },
            )
    except KeyboardInterrupt:
        pass
    except PipelineError as exc:
        raise click.ClickException(str(exc)) from exc
    finally:
        pipeline.stop()

    payload = {
        "gesture": gesture,
        "captured_at": time.time(),
        "samples": records,
    }
    output_path = output_path.expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    click.echo(f"Recorded {len(records)} samples: {output_path}")


def _build_cursor_tracker(
    hid: VirtualHIDDevice,
    settings: dict[str, Any],
    runtime: GestureRuntime,
) -> CursorTracker:
    smoothing = settings.get("smoothing", {})
    if not isinstance(smoothing, dict):
        smoothing = {}

    matrix = None
    calibration_file = calibration_path(None)
    if calibration_file.exists():
        matrix = load_calibration(calibration_file)

    return CursorTracker(
        hid,
        matrix=matrix,
        cursor_speed=_float_setting(settings, "cursor_speed", DEFAULT_CURSOR_SPEED),
        process_noise=_float_setting(
            smoothing,
            "process_noise",
            DEFAULT_CURSOR_PROCESS_NOISE,
        ),
        measurement_noise=_float_setting(
            smoothing,
            "measurement_noise",
            DEFAULT_CURSOR_MEASUREMENT_NOISE,
        ),
        dead_zone=_float_setting(settings, "dead_zone", DEFAULT_CURSOR_DEAD_ZONE),
        cursor_landmark=runtime.cursor_landmark,
    )


def _config_mtime(config_path: Path) -> int:
    try:
        return config_path.stat().st_mtime_ns
    except OSError as exc:
        raise click.ClickException(f"could not stat config file: {config_path}") from exc


def _reload_if_config_changed(
    config_path: Path,
    known_mtime: int,
    runtime: GestureRuntime,
    hid: VirtualHIDDevice,
    tracker: CursorTracker,
) -> tuple[int, GestureRuntime, CursorTracker]:
    current_mtime = _config_mtime(config_path)
    if current_mtime == known_mtime:
        return known_mtime, runtime, tracker

    settings = _load_settings(config_path)
    candidate_runtime = GestureRuntime(str(config_path), hid)
    candidate_runtime.load_config()
    candidate_tracker = _build_cursor_tracker(hid, settings, candidate_runtime)
    return current_mtime, candidate_runtime, candidate_tracker


def _load_settings(config_path: Path) -> dict[str, Any]:
    try:
        raw_config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except OSError as exc:
        raise click.ClickException(str(exc)) from exc
    except yaml.YAMLError as exc:
        raise click.ClickException(f"config file must contain valid YAML: {exc}") from exc

    if not isinstance(raw_config, dict):
        raise click.ClickException("configuration root must be a mapping")
    settings = raw_config.get("settings", {})
    if settings is None:
        return {}
    if not isinstance(settings, dict):
        raise click.ClickException("settings must be a mapping")
    return settings


def _print_gesture_table(rules: list[GestureRule]) -> None:
    rows = [
        (
            rule.name,
            ",".join(sorted(rule.modes)),
            _format_trigger(rule),
            _format_actions(rule),
        )
        for rule in rules
    ]
    headers = ("name", "modes", "trigger", "actions")
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows)) if rows else len(headers[index])
        for index in range(len(headers))
    ]
    click.echo(_format_row(headers, widths))
    click.echo(_format_row(tuple("-" * width for width in widths), widths))
    for row in rows:
        click.echo(_format_row(row, widths))


def _format_row(values: tuple[str, str, str, str], widths: list[int]) -> str:
    return "  ".join(value.ljust(widths[index]) for index, value in enumerate(values))


def _format_trigger(rule: GestureRule) -> str:
    if rule.trigger_type == "sequence":
        return " > ".join(rule.sequence)
    if rule.primitive is None:
        return "-"
    if rule.trigger_type == "active":
        trigger = rule.primitive
    else:
        trigger = f"{rule.primitive}:{rule.trigger_type}"
    if rule.release_primitive is not None and rule.release_type is not None:
        return f"{trigger} -> {rule.release_primitive}:{rule.release_type}"
    return trigger


def _format_actions(rule: GestureRule) -> str:
    formatted = []
    for action in rule.actions:
        if action.params:
            params = ", ".join(f"{name}={value}" for name, value in action.params.items())
            formatted.append(f"{action.type}({params})")
        else:
            formatted.append(action.type)
    return "; ".join(formatted)


def _landmark_to_dict(point: Any) -> dict[str, float]:
    if all(hasattr(point, attr) for attr in ("x", "y")):
        return {
            "x": float(point.x),
            "y": float(point.y),
            "z": float(getattr(point, "z", 0.0)),
        }
    return {
        "x": float(point[0]),
        "y": float(point[1]),
        "z": float(point[2]) if len(point) > 2 else 0.0,
    }


def _float_setting(settings: dict[str, Any], name: str, default: float) -> float:
    value = settings.get(name, default)
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise click.ClickException(f"settings.{name} must be numeric") from exc
    if not math.isfinite(number):
        raise click.ClickException(f"settings.{name} must be finite")
    return number


def _int_setting(settings: dict[str, Any], name: str, default: int) -> int:
    value = settings.get(name, default)
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise click.ClickException(f"settings.{name} must be an integer") from exc
    if not math.isfinite(float(number)) or number <= 0:
        raise click.ClickException(f"settings.{name} must be positive")
    return number


if __name__ == "__main__":
    main()


__all__ = ["main", "resolve_config_path"]
