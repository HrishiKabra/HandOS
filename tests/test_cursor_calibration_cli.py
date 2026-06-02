from __future__ import annotations

import builtins
import importlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from click.testing import CliRunner


def test_calibration_save_load_apply_and_numpy_fallback_transform(tmp_path, monkeypatch):
    from handos.calibration import (
        apply_transform,
        compute_perspective_transform,
        load_calibration,
        save_calibration,
    )

    calibration_file = tmp_path / "calibration.json"
    matrix = np.array(
        [
            [100.0, 0.0, 10.0],
            [0.0, 200.0, 20.0],
            [0.0, 0.0, 1.0],
        ],
    )

    saved_path = save_calibration(matrix, calibration_file)

    assert saved_path == calibration_file
    np.testing.assert_allclose(load_calibration(calibration_file), matrix)
    assert apply_transform(matrix, (0.25, 0.50)) == pytest.approx((35.0, 120.0))

    monkeypatch.setitem(sys.modules, "cv2", None)
    transform = compute_perspective_transform(
        [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
        [(0.0, 0.0), (100.0, 0.0), (100.0, 200.0), (0.0, 200.0)],
    )

    assert apply_transform(transform, (0.25, 0.5)) == pytest.approx((25.0, 100.0))


def test_calibration_window_is_positioned_for_screen_space_targets():
    from handos.calibration import _configure_calibration_window

    fake_cv2 = SimpleNamespace(
        WINDOW_NORMAL=1,
        WND_PROP_FULLSCREEN=2,
        WINDOW_FULLSCREEN=3,
        calls=[],
    )

    def record(name):
        def inner(*args):
            fake_cv2.calls.append((name, args))

        return inner

    fake_cv2.namedWindow = record("namedWindow")
    fake_cv2.moveWindow = record("moveWindow")
    fake_cv2.resizeWindow = record("resizeWindow")
    fake_cv2.setWindowProperty = record("setWindowProperty")

    _configure_calibration_window(fake_cv2, "HandOS calibration", 1920, 1080)

    assert ("namedWindow", ("HandOS calibration", fake_cv2.WINDOW_NORMAL)) in fake_cv2.calls
    assert ("moveWindow", ("HandOS calibration", 0, 0)) in fake_cv2.calls
    assert ("resizeWindow", ("HandOS calibration", 1920, 1080)) in fake_cv2.calls
    assert (
        "setWindowProperty",
        (
            "HandOS calibration",
            fake_cv2.WND_PROP_FULLSCREEN,
            fake_cv2.WINDOW_FULLSCREEN,
        ),
    ) in fake_cv2.calls


def test_cursor_tracker_baselines_then_moves_and_accepts_object_landmarks():
    from handos.cursor import CursorTracker

    hid = FakeHID()
    tracker = CursorTracker(
        hid,
        matrix=np.array([[1000.0, 0.0, 0.0], [0.0, 500.0, 0.0], [0.0, 0.0, 1.0]]),
        screen_size=(1000, 500),
        cursor_speed=1.0,
        process_noise=0.0,
        measurement_noise=0.0,
        dead_zone=0.0,
        cursor_landmark=8,
    )

    first = make_landmarks(index=(0.10, 0.20), middle=(0.50, 0.60))
    second = make_landmarks(index=(0.20, 0.25), middle=(0.50, 0.60))

    assert tracker.update(first, timestamp=1.0) == pytest.approx((100.0, 100.0))
    assert hid.moves == []

    next_position = tracker.update(second, timestamp=1.1)

    assert next_position is not None
    assert hid.moves
    assert hid.moves[-1][0] > 0.0
    assert hid.moves[-1][1] > 0.0

    hid.moves.clear()
    tracker = CursorTracker(
        hid,
        matrix=np.array([[100.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, 0.0, 1.0]]),
        screen_size=(100, 100),
        cursor_speed=1.0,
        process_noise=0.0,
        measurement_noise=0.0,
        dead_zone=0.0,
        cursor_landmark=8,
    )
    tracker.set_cursor_landmark(12)

    tracker.update(
        make_object_landmarks(index=(0.10, 0.20), middle=(0.25, 0.40)),
        timestamp=2.0,
    )
    tracker.update(
        make_object_landmarks(index=(0.90, 0.90), middle=(0.35, 0.45)),
        timestamp=2.1,
    )

    assert hid.moves
    assert hid.moves[-1][0] > 0.0
    assert hid.moves[-1][1] > 0.0


def test_cursor_tracker_can_be_deactivated_without_moving():
    from handos.cursor import CursorTracker

    hid = FakeHID()
    tracker = CursorTracker(
        hid,
        matrix=np.eye(3),
        screen_size=(1, 1),
        cursor_speed=1.0,
        process_noise=0.0,
        measurement_noise=0.0,
        dead_zone=0.0,
    )

    tracker.set_active(False)

    assert tracker.update(make_landmarks(index=(0.20, 0.30)), timestamp=1.0) is None
    assert hid.moves == []


def test_cli_validate_prints_gesture_table_for_temp_config(tmp_path):
    from handos.cli import main

    config_path = write_config(
        tmp_path,
        {
            "settings": {"default_mode": "cursor", "cooldown_ms": 0},
            "modes": ["cursor", "media"],
            "gestures": [
                {
                    "name": "left_click",
                    "mode": "cursor",
                    "trigger": "PINCH:down",
                    "action": {"type": "click", "button": "left"},
                },
                {
                    "name": "switch_media",
                    "mode": "cursor",
                    "trigger": "SWIPE_UP",
                    "action": {"type": "switch_mode", "mode": "media"},
                },
            ],
        },
    )

    result = CliRunner().invoke(main, ["validate", "--config", str(config_path)])

    assert result.exit_code == 0
    assert "left_click" in result.output
    assert "PINCH:down" in result.output
    assert "click" in result.output
    assert "switch_media" in result.output


def test_cli_benchmark_delegates_to_kalman_benchmark(monkeypatch, tmp_path):
    from handos.cli import main

    seen: dict[str, list[str]] = {}

    def fake_main(argv):
        seen["argv"] = list(argv)
        return 0

    import kalman_benchmark

    monkeypatch.setattr(kalman_benchmark, "main", fake_main)
    output_path = tmp_path / "plot.png"

    result = CliRunner().invoke(
        main,
        ["benchmark", "--no-show", "--output", str(output_path)],
    )

    assert result.exit_code == 0
    assert seen["argv"] == ["--no-show", "--output", str(output_path)]


def test_cli_resolve_config_priority(tmp_path, monkeypatch):
    from handos.cli import resolve_config_path

    explicit = tmp_path / "explicit.yaml"
    explicit.write_text("gestures: []\n", encoding="utf-8")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    cwd_config = cwd / "handos.yaml"
    cwd_config.write_text("gestures: []\n", encoding="utf-8")
    fake_home = tmp_path / "home"
    home_config = fake_home / ".handos" / "handos.yaml"

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.chdir(cwd)

    assert resolve_config_path(str(explicit)) == explicit
    assert resolve_config_path(None) == cwd_config

    cwd_config.unlink()

    assert resolve_config_path(None) == home_config


def test_cli_hot_reload_reloads_runtime_and_cursor_settings(tmp_path):
    from handos.cli import (
        _build_cursor_tracker,
        _config_mtime,
        _load_settings,
        _reload_if_config_changed,
    )
    from handos.hid_device import VirtualHIDDevice
    from handos.runtime import GestureRuntime

    config_path = write_config(
        tmp_path,
        {
            "settings": {
                "default_mode": "cursor",
                "cursor_speed": 1.0,
                "cooldown_ms": 0,
            },
            "modes": ["cursor", "media"],
            "gestures": [],
        },
    )
    hid = VirtualHIDDevice(dry_run=True)
    runtime = GestureRuntime(str(config_path), hid)
    runtime.load_config()
    tracker = _build_cursor_tracker(hid, _load_settings(config_path), runtime)
    known_mtime = _config_mtime(config_path)

    unchanged_mtime, unchanged_runtime, unchanged_tracker = _reload_if_config_changed(
        config_path,
        known_mtime,
        runtime,
        hid,
        tracker,
    )
    assert unchanged_mtime == known_mtime
    assert unchanged_runtime is runtime
    assert unchanged_tracker is tracker

    config_path.write_text(
        yaml.safe_dump(
            {
                "settings": {
                    "default_mode": "media",
                    "cursor_speed": 2.5,
                    "cooldown_ms": 0,
                },
                "modes": ["cursor", "media"],
                "gestures": [],
            },
        ),
        encoding="utf-8",
    )
    os.utime(
        config_path,
        ns=(known_mtime + 1_000_000_000, known_mtime + 1_000_000_000),
    )

    reloaded_mtime, reloaded_runtime, reloaded_tracker = _reload_if_config_changed(
        config_path,
        known_mtime,
        runtime,
        hid,
        tracker,
    )

    assert reloaded_mtime != known_mtime
    assert reloaded_runtime is not runtime
    assert reloaded_tracker is not tracker
    assert reloaded_tracker.cursor_speed == pytest.approx(2.5)
    assert reloaded_runtime.get_current_mode() == "media"
    assert runtime.get_current_mode() == "cursor"


def test_cli_hot_reload_failure_leaves_runtime_and_tracker_unchanged(tmp_path):
    from handos.cli import (
        _build_cursor_tracker,
        _config_mtime,
        _load_settings,
        _reload_if_config_changed,
    )
    from handos.hid_device import VirtualHIDDevice
    from handos.runtime import GestureRuntime

    config_path = write_config(
        tmp_path,
        {
            "settings": {
                "default_mode": "cursor",
                "cursor_speed": 1.0,
                "cooldown_ms": 0,
            },
            "modes": ["cursor", "media"],
            "gestures": [],
        },
    )
    hid = VirtualHIDDevice(dry_run=True)
    runtime = GestureRuntime(str(config_path), hid)
    runtime.load_config()
    tracker = _build_cursor_tracker(hid, _load_settings(config_path), runtime)
    known_mtime = _config_mtime(config_path)

    config_path.write_text(
        yaml.safe_dump(
            {
                "settings": {
                    "default_mode": "media",
                    "cursor_speed": -1,
                    "cooldown_ms": 0,
                },
                "modes": ["cursor", "media"],
                "gestures": [],
            },
        ),
        encoding="utf-8",
    )
    os.utime(
        config_path,
        ns=(known_mtime + 1_000_000_000, known_mtime + 1_000_000_000),
    )

    with pytest.raises(ValueError, match="cursor_speed"):
        _reload_if_config_changed(
            config_path,
            known_mtime,
            runtime,
            hid,
            tracker,
        )

    assert runtime.get_current_mode() == "cursor"
    assert tracker.cursor_speed == pytest.approx(1.0)


def test_pipeline_and_hud_import_without_optional_camera_or_gui_deps(monkeypatch):
    original_import = builtins.__import__
    blocked = {"cv2", "mediapipe", "tkinter"}

    def guarded_import(name, *args, **kwargs):
        if name.split(".", 1)[0] in blocked:
            raise AssertionError(f"{name} should not be imported at module import time")
        return original_import(name, *args, **kwargs)

    sys.modules.pop("handos.pipeline", None)
    sys.modules.pop("handos.hud", None)
    monkeypatch.setattr(builtins, "__import__", guarded_import)

    importlib.import_module("handos.pipeline")
    importlib.import_module("handos.hud")


class FakeHID:
    def __init__(self) -> None:
        self.moves: list[tuple[float, float]] = []

    def move_relative(self, dx: float, dy: float) -> None:
        self.moves.append((dx, dy))


def make_landmarks(
    *,
    index: tuple[float, float],
    middle: tuple[float, float] = (0.0, 0.0),
) -> list[tuple[float, float, float]]:
    points = [(0.0, 0.0, 0.0) for _ in range(21)]
    points[8] = (index[0], index[1], 0.0)
    points[12] = (middle[0], middle[1], 0.0)
    return points


def make_object_landmarks(
    *,
    index: tuple[float, float],
    middle: tuple[float, float],
) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(x=x, y=y, z=z)
        for x, y, z in make_landmarks(index=index, middle=middle)
    ]


def write_config(tmp_path: Path, config: dict) -> Path:
    path = tmp_path / "handos.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path
