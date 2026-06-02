from __future__ import annotations

from types import SimpleNamespace

import pytest
import yaml

from handos.runtime import GestureConfigError, GestureRuntime, PrimitiveDetector


class FakeHID:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object, bool | None]] = []

    def click(self, button: str, down: bool) -> None:
        self.calls.append(("click", button, down))

    def key(self, keycode: int, down: bool) -> None:
        self.calls.append(("key", keycode, down))

    def consumer_key(self, usage: str | int, down: bool) -> None:
        self.calls.append(("consumer_key", usage, down))


def write_config(tmp_path, config: dict) -> str:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "handos.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return str(path)


def runtime_config(*gestures: dict, modes: list[str] | None = None) -> dict:
    mode_names = modes or ["desktop", "media"]
    return {
        "settings": {
            "default_mode": mode_names[0],
            "active": True,
            "cursor_landmark": 8,
            "cooldown_ms": 0,
            "hold_ms": 250,
            "sequence_window_ms": 500,
        },
        "modes": mode_names,
        "gestures": list(gestures),
    }


def rule(
    name: str,
    trigger: str | dict,
    action: dict,
    *,
    mode: str | None = "desktop",
    modes: list[str] | None = None,
    **extra,
) -> dict:
    data = {
        "name": name,
        "trigger": trigger,
        "action": action,
    }
    if modes is not None:
        data["modes"] = modes
    elif mode is not None:
        data["mode"] = mode
    data.update(extra)
    return data


def landmarks(
    *,
    index: bool = False,
    middle: bool = False,
    ring: bool = False,
    pinky: bool = False,
    thumb: bool = False,
    wrist: tuple[float, float] = (0.0, 1.0),
) -> list[tuple[float, float, float]]:
    points = [(0.0, 0.0, 0.0) for _ in range(21)]
    points[0] = (*wrist, 0.0)
    points[1] = (-0.24, 0.72, 0.0)
    points[2] = (-0.32, 0.64, 0.0)
    points[3] = (-0.42, 0.58, 0.0)
    points[4] = (-0.54, 0.52, 0.0) if thumb else (0.26, 0.78, 0.0)

    finger_specs = {
        "index": (5, 6, 7, 8, -0.16, index),
        "middle": (9, 10, 11, 12, 0.0, middle),
        "ring": (13, 14, 15, 16, 0.16, ring),
        "pinky": (17, 18, 19, 20, 0.32, pinky),
    }
    for mcp, pip, dip, tip, x, is_extended in finger_specs.values():
        points[mcp] = (x, 0.55, 0.0)
        if is_extended:
            points[pip] = (x, 0.34, 0.0)
            points[dip] = (x, 0.20, 0.0)
            points[tip] = (x, 0.06, 0.0)
        else:
            points[pip] = (x, 0.63, 0.0)
            points[dip] = (x, 0.72, 0.0)
            points[tip] = (x, 0.82, 0.0)
    return points


def pinch_landmarks(target: str = "index") -> list[tuple[float, float, float]]:
    points = landmarks(index=True, middle=True, ring=False, pinky=False, thumb=True)
    points[4] = (-0.02, 0.34, 0.0)
    if target == "index":
        points[8] = (0.01, 0.34, 0.0)
        points[12] = (0.0, 0.06, 0.0)
    else:
        points[8] = (-0.16, 0.06, 0.0)
        points[12] = (0.01, 0.34, 0.0)
    return points


def object_landmarks() -> list[SimpleNamespace]:
    return [SimpleNamespace(x=x, y=y, z=z) for x, y, z in landmarks(index=True)]


def test_config_parsing_accepts_valid_rules_and_rejects_bad_modes_gestures_and_actions(
    tmp_path,
):
    valid_path = write_config(
        tmp_path,
        runtime_config(
            rule(
                "left_click",
                "PINCH:down",
                {"type": "click", "button": "left"},
                cooldown_ms=100,
            ),
            rule(
                "mode_switch",
                "PEACE:hold",
                {"type": "switch_mode", "mode": "media"},
                hold_ms=200,
            ),
            rule(
                "sequence",
                {"sequence": ["FIST", "OPEN"], "window_ms": 450},
                {"type": "key", "combo": "ctrl+up"},
            ),
        ),
    )
    runtime = GestureRuntime(valid_path, FakeHID())

    runtime.load_config()

    assert [gesture.name for gesture in runtime.rules] == [
        "left_click",
        "mode_switch",
        "sequence",
    ]
    assert runtime.get_current_mode() == "desktop"

    invalid_cases = [
        (
            runtime_config(rule("bad_primitive", "WAVE:down", {"type": "click"})),
            "unknown primitive",
        ),
        (
            runtime_config(
                rule("bad_action", "PINCH:down", {"type": "teleport"}),
            ),
            "unknown action",
        ),
        (
            runtime_config(
                rule(
                    "bad_mode",
                    "PINCH:down",
                    {"type": "click", "button": "left"},
                    mode="gaming",
                ),
            ),
            "unknown mode",
        ),
        (
            runtime_config(
                rule(
                    "bad_target",
                    "PINCH:down",
                    {"type": "switch_mode", "mode": "gaming"},
                ),
            ),
            "unknown mode",
        ),
        (
            runtime_config(
                rule(
                    "",
                    "PINCH:down",
                    {"type": "click", "button": "left"},
                ),
            ),
            "gesture name",
        ),
        (
            runtime_config(
                rule(
                    "bad_hold",
                    "PINCH:hold",
                    {"type": "click", "button": "left"},
                    hold_ms=-1,
                ),
            ),
            "hold_ms",
        ),
    ]
    for index, (config, message) in enumerate(invalid_cases):
        bad_path = write_config(tmp_path / f"case_{index}", config)
        with pytest.raises(GestureConfigError, match=message):
            GestureRuntime(bad_path, FakeHID()).load_config()


def test_prompt_style_yaml_config_with_mode_objects_targets_and_sequence_lists(tmp_path):
    config_path = write_config(
        tmp_path,
        {
            "settings": {"default_mode": "cursor", "cooldown_ms": 0},
            "modes": [
                {"name": "cursor", "color": "#60d4f0"},
                {"name": "media", "color": "#c8f060"},
            ],
            "gestures": [
                {
                    "name": "switch_to_media",
                    "trigger": "SWIPE_UP",
                    "modes": ["cursor"],
                    "action": {"type": "switch_mode", "target": "media"},
                },
                {
                    "name": "screenshot",
                    "trigger": ["PEACE", "FIST", "PEACE"],
                    "sequence_window_ms": 1000,
                    "modes": ["cursor"],
                    "action": {"type": "shell", "cmd": "echo screenshot"},
                },
            ],
        },
    )

    runtime = GestureRuntime(config_path, FakeHID())
    runtime.load_config()

    assert runtime.get_current_mode() == "cursor"
    assert runtime.rules[0].actions[0].params["mode"] == "media"
    assert runtime.rules[1].trigger_type == "sequence"
    assert runtime.rules[1].sequence == ("PEACE", "FIST", "PEACE")
    assert runtime.rules[1].actions[0].params["command"] == "echo screenshot"


def test_primitive_detection_classifies_core_hand_shapes_and_object_landmarks():
    detector = PrimitiveDetector()

    assert "POINT" in detector.detect(landmarks(index=True), timestamp=0.0)
    assert "POINT" in detector.detect(object_landmarks(), timestamp=0.1)
    assert "PEACE" in detector.detect(
        landmarks(index=True, middle=True),
        timestamp=0.2,
    )
    assert "FIST" in detector.detect(landmarks(), timestamp=0.3)
    assert "PINCH" in detector.detect(pinch_landmarks("index"), timestamp=0.4)
    assert "PINCH_MID" in detector.detect(pinch_landmarks("middle"), timestamp=0.5)
    assert "OPEN" in detector.detect(
        landmarks(index=True, middle=True, ring=True, pinky=True, thumb=True),
        timestamp=0.6,
    )


def test_swipe_detection_uses_wrist_motion_between_frames():
    detector = PrimitiveDetector()

    assert "SWIPE_LEFT" not in detector.detect(
        landmarks(wrist=(0.60, 0.70)),
        timestamp=0.0,
    )

    primitives = detector.detect(landmarks(wrist=(0.20, 0.70)), timestamp=0.1)
    assert "SWIPE_LEFT" in primitives

    primitives = detector.detect(landmarks(wrist=(0.80, 0.70)), timestamp=0.2)
    assert "SWIPE_RIGHT" in primitives

    primitives = detector.detect(landmarks(wrist=(0.80, 0.20)), timestamp=0.3)
    assert "SWIPE_UP" in primitives

    primitives = detector.detect(landmarks(wrist=(0.80, 0.80)), timestamp=0.4)
    assert "SWIPE_DOWN" in primitives


def test_down_and_up_triggers_fire_once_on_edges(tmp_path):
    hid = FakeHID()
    config_path = write_config(
        tmp_path,
        runtime_config(
            rule(
                "left_click",
                "PINCH:down",
                {"type": "click", "button": "left"},
            ),
            rule(
                "release",
                "PINCH:up",
                {"type": "mouse_up", "button": "left"},
            ),
        ),
    )
    runtime = GestureRuntime(config_path, hid)
    runtime.load_config()

    runtime.process_frame(landmarks(), 0.0)
    runtime.process_frame(pinch_landmarks(), 0.1)
    runtime.process_frame(pinch_landmarks(), 0.2)
    runtime.process_frame(landmarks(), 0.3)

    assert hid.calls == [
        ("click", "left", True),
        ("click", "left", False),
        ("click", "left", False),
    ]
    assert runtime.last_fired_gesture == "release"


def test_release_trigger_arms_on_trigger_and_fires_on_release(tmp_path):
    hid = FakeHID()
    config_path = write_config(
        tmp_path,
        runtime_config(
            rule(
                "left_click",
                "PINCH:down",
                {"type": "click", "button": "left"},
                release="PINCH:up",
            ),
        ),
    )
    runtime = GestureRuntime(config_path, hid)
    runtime.load_config()

    runtime.process_frame(landmarks(), 0.0)
    runtime.process_frame(pinch_landmarks(), 0.1)
    runtime.process_frame(pinch_landmarks(), 0.2)
    assert hid.calls == []

    runtime.process_frame(landmarks(), 0.3)
    runtime.process_frame(landmarks(), 0.4)

    assert hid.calls == [
        ("click", "left", True),
        ("click", "left", False),
    ]
    assert runtime.last_fired_gesture == "left_click"


def test_hold_gesture_fires_after_hold_ms_and_not_before(tmp_path):
    hid = FakeHID()
    config_path = write_config(
        tmp_path,
        runtime_config(
            rule(
                "held_pinching",
                "PINCH:hold",
                {"type": "mouse_down", "button": "left"},
                hold_ms=200,
            ),
        ),
    )
    runtime = GestureRuntime(config_path, hid)
    runtime.load_config()

    runtime.process_frame(pinch_landmarks(), 1.0)
    runtime.process_frame(pinch_landmarks(), 1.15)
    assert hid.calls == []

    runtime.process_frame(pinch_landmarks(), 1.21)
    runtime.process_frame(pinch_landmarks(), 1.40)
    assert hid.calls == [("click", "left", True)]

    runtime.process_frame(landmarks(), 1.50)
    runtime.process_frame(pinch_landmarks(), 1.60)
    runtime.process_frame(pinch_landmarks(), 1.82)
    assert hid.calls == [
        ("click", "left", True),
        ("click", "left", True),
    ]


def test_tracking_lost_clears_primitives_and_releases_held_drag(tmp_path):
    hid = FakeHID()
    config_path = write_config(
        tmp_path,
        runtime_config(
            rule(
                "drag_start",
                "PINCH:hold",
                {"type": "mouse_down", "button": "left"},
                hold_ms=200,
            ),
            rule(
                "drag_release",
                "PINCH:up",
                {"type": "mouse_up", "button": "left"},
            ),
        ),
    )
    runtime = GestureRuntime(config_path, hid)
    runtime.load_config()

    runtime.process_frame(pinch_landmarks(), 1.0)
    runtime.process_frame(pinch_landmarks(), 1.25)
    assert hid.calls == [("click", "left", True)]

    runtime.process_tracking_lost(1.30)

    assert hid.calls == [
        ("click", "left", True),
        ("click", "left", False),
    ]
    assert runtime._previous_primitives == set()
    assert runtime.rules[0].state == "IDLE"


def test_sequence_fires_within_window_and_not_outside(tmp_path):
    hid = FakeHID()
    config_path = write_config(
        tmp_path,
        runtime_config(
            rule(
                "fist_open",
                {"sequence": ["FIST", "OPEN"], "window_ms": 400},
                {"type": "key", "combo": "a"},
            ),
        ),
    )
    runtime = GestureRuntime(config_path, hid)
    runtime.load_config()

    runtime.process_frame(landmarks(), 0.0)
    runtime.process_frame(
        landmarks(index=True, middle=True, ring=True, pinky=True, thumb=True),
        0.30,
    )
    assert hid.calls == [
        ("key", 0x04, True),
        ("key", 0x04, False),
    ]

    hid.calls.clear()
    runtime.process_frame(landmarks(index=True), 1.0)
    runtime.process_frame(landmarks(), 2.0)
    runtime.process_frame(
        landmarks(index=True, middle=True, ring=True, pinky=True, thumb=True),
        2.60,
    )
    assert hid.calls == []


def test_mode_filtering_and_switch_mode_action(tmp_path):
    hid = FakeHID()
    config_path = write_config(
        tmp_path,
        runtime_config(
            rule(
                "desktop_click",
                "PINCH:down",
                {"type": "click", "button": "left"},
                mode="desktop",
            ),
            rule(
                "to_media",
                "PEACE:down",
                {"type": "switch_mode", "mode": "media"},
                mode="desktop",
            ),
            rule(
                "media_key",
                "PINCH:down",
                {"type": "key", "combo": "media_play_pause"},
                mode="media",
            ),
        ),
    )
    runtime = GestureRuntime(config_path, hid)
    runtime.load_config()

    runtime.process_frame(pinch_landmarks(), 0.0)
    runtime.process_frame(landmarks(), 0.1)
    runtime.process_frame(landmarks(index=True, middle=True), 0.2)
    runtime.process_frame(landmarks(), 0.3)
    runtime.process_frame(pinch_landmarks(), 0.4)

    assert runtime.get_current_mode() == "media"
    assert hid.calls == [
        ("click", "left", True),
        ("click", "left", False),
        ("consumer_key", "play_pause", True),
        ("consumer_key", "play_pause", False),
    ]


def test_toggle_active_pauses_normal_actions_and_can_reenable(tmp_path):
    hid = FakeHID()
    config_path = write_config(
        tmp_path,
        runtime_config(
            rule(
                "left_click",
                "PINCH:down",
                {"type": "click", "button": "left"},
            ),
            rule(
                "toggle",
                "PEACE:down",
                {"type": "toggle_active"},
            ),
        ),
    )
    runtime = GestureRuntime(config_path, hid)
    runtime.load_config()

    runtime.process_frame(landmarks(index=True, middle=True), 0.0)
    assert not runtime.active

    runtime.process_frame(landmarks(), 0.1)
    runtime.process_frame(pinch_landmarks(), 0.2)
    assert hid.calls == []

    runtime.process_frame(landmarks(), 0.3)
    runtime.process_frame(landmarks(index=True, middle=True), 0.4)
    runtime.process_frame(landmarks(), 0.5)
    runtime.process_frame(pinch_landmarks(), 0.6)

    assert runtime.active
    assert hid.calls == [
        ("click", "left", True),
        ("click", "left", False),
    ]


def test_key_combo_parsing_dispatches_keyboard_and_consumer_reports(tmp_path):
    hid = FakeHID()
    config_path = write_config(
        tmp_path,
        runtime_config(
            rule(
                "copy",
                "POINT:down",
                {"type": "key", "combo": "cmd+shift+a"},
            ),
            rule(
                "play",
                "PEACE:down",
                {"type": "key", "combo": "media_play_pause"},
            ),
        ),
    )
    runtime = GestureRuntime(config_path, hid)
    runtime.load_config()

    runtime.process_frame(landmarks(index=True), 0.0)
    runtime.process_frame(landmarks(), 0.1)
    runtime.process_frame(landmarks(index=True, middle=True), 0.2)

    assert hid.calls == [
        ("key", 0xE3, True),
        ("key", 0xE1, True),
        ("key", 0x04, True),
        ("key", 0x04, False),
        ("key", 0xE1, False),
        ("key", 0xE3, False),
        ("consumer_key", "play_pause", True),
        ("consumer_key", "play_pause", False),
    ]


def test_set_cursor_landmark_action_updates_runtime_property(tmp_path):
    config_path = write_config(
        tmp_path,
        runtime_config(
            rule(
                "use_middle",
                "PEACE:down",
                {"type": "set_cursor_landmark", "landmark": 12},
            ),
        ),
    )
    runtime = GestureRuntime(config_path, FakeHID())
    runtime.load_config()

    runtime.process_frame(landmarks(index=True, middle=True), 0.0)

    assert runtime.cursor_landmark == 12
    assert runtime.last_fired_gesture == "use_middle"


def test_shell_action_uses_popen_without_waiting(tmp_path, monkeypatch):
    popen_calls = []

    class FakeProcess:
        def wait(self):  # pragma: no cover - fails if called
            raise AssertionError("shell action must not wait")

    def fake_popen(command, **kwargs):
        popen_calls.append((command, kwargs))
        return FakeProcess()

    monkeypatch.setattr("handos.runtime.subprocess.Popen", fake_popen)
    config_path = write_config(
        tmp_path,
        runtime_config(
            rule(
                "shell",
                "POINT:down",
                {"type": "shell", "command": "echo hello"},
            ),
        ),
    )
    runtime = GestureRuntime(config_path, FakeHID())
    runtime.load_config()

    runtime.process_frame(landmarks(index=True), 0.0)

    assert popen_calls == [("echo hello", {"shell": True})]
