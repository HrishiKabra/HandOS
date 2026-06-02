from __future__ import annotations

import math
import re
import subprocess
from dataclasses import dataclass, field
from typing import Any

import yaml

from .hid_device import VirtualHIDDevice


PRIMITIVE_NAMES = frozenset(
    {
        "POINT",
        "PEACE",
        "THREE",
        "OPEN",
        "FIST",
        "PINCH",
        "PINCH_MID",
        "GUN",
        "OK",
        "THUMBS_UP",
        "SWIPE_LEFT",
        "SWIPE_RIGHT",
        "SWIPE_UP",
        "SWIPE_DOWN",
    },
)

PRIMITIVE_ORDER = (
    "POINT",
    "PEACE",
    "THREE",
    "OPEN",
    "FIST",
    "PINCH",
    "PINCH_MID",
    "GUN",
    "OK",
    "THUMBS_UP",
    "SWIPE_LEFT",
    "SWIPE_RIGHT",
    "SWIPE_UP",
    "SWIPE_DOWN",
)

TRIGGER_SUFFIXES = frozenset({"down", "up", "hold"})
ACTION_TYPES = frozenset(
    {
        "click",
        "mouse_down",
        "mouse_up",
        "key",
        "shell",
        "switch_mode",
        "toggle_active",
        "set_cursor_landmark",
    },
)
BUTTON_NAMES = frozenset({"left", "right", "middle"})

DEFAULT_MODE = "desktop"
DEFAULT_CURSOR_LANDMARK = 8
DEFAULT_COOLDOWN_MS = 300
DEFAULT_HOLD_MS = 500
DEFAULT_SEQUENCE_WINDOW_MS = 600
DEFAULT_PINCH_THRESHOLD = 0.28
DEFAULT_SWIPE_VELOCITY = 1.8
DEFAULT_SWIPE_DISTANCE = 0.16
DEFAULT_SWIPE_DOMINANCE = 1.35
SAFE_HAND_SIZE_FLOOR = 1e-3

RULE_STATES = frozenset({"IDLE", "DETECTING", "CONFIRMED", "COOLDOWN"})

MODIFIER_USAGES = {
    "ctrl": 0xE0,
    "control": 0xE0,
    "shift": 0xE1,
    "alt": 0xE2,
    "option": 0xE2,
    "cmd": 0xE3,
    "command": 0xE3,
}

KEY_USAGES = {
    **{chr(ord("a") + offset): 0x04 + offset for offset in range(26)},
    **{str(number): usage for number, usage in zip(range(1, 10), range(0x1E, 0x27))},
    "0": 0x27,
    "enter": 0x28,
    "return": 0x28,
    "escape": 0x29,
    "esc": 0x29,
    "tab": 0x2B,
    "space": 0x2C,
    "right": 0x4F,
    "left": 0x50,
    "down": 0x51,
    "up": 0x52,
}

CONSUMER_ALIASES = {
    "media_play_pause": "play_pause",
    "media_next": "next_track",
    "media_previous": "previous_track",
    "volume_up": "volume_up",
    "volume_down": "volume_down",
    "mute": "mute",
}


class GestureConfigError(RuntimeError):
    """Raised when a HandOS gesture configuration is invalid."""


@dataclass(frozen=True)
class DetectorSettings:
    pinch_threshold: float = DEFAULT_PINCH_THRESHOLD
    swipe_velocity: float = DEFAULT_SWIPE_VELOCITY
    swipe_distance: float = DEFAULT_SWIPE_DISTANCE
    swipe_dominance: float = DEFAULT_SWIPE_DOMINANCE
    hand_size_floor: float = SAFE_HAND_SIZE_FLOOR


@dataclass(frozen=True)
class LandmarkPoint:
    x: float
    y: float
    z: float = 0.0


@dataclass(frozen=True)
class GestureAction:
    type: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class GestureRule:
    name: str
    modes: frozenset[str]
    trigger_type: str
    actions: tuple[GestureAction, ...]
    primitive: str | None = None
    release_type: str | None = None
    release_primitive: str | None = None
    sequence: tuple[str, ...] = ()
    cooldown_ms: int = DEFAULT_COOLDOWN_MS
    hold_ms: int = DEFAULT_HOLD_MS
    sequence_window_ms: int = DEFAULT_SEQUENCE_WINDOW_MS
    state: str = "IDLE"
    active_since: float | None = None
    hold_fired: bool = False
    awaiting_release: bool = False
    cooldown_until: float = 0.0

    def has_action_type(self, action_type: str) -> bool:
        return any(action.type == action_type for action in self.actions)


class PrimitiveDetector:
    """Detects geometric hand primitives from MediaPipe-style landmarks."""

    def __init__(self, settings: DetectorSettings | None = None) -> None:
        self.settings = settings or DetectorSettings()
        self._last_wrist: tuple[float, float, float] | None = None

    def reset(self) -> None:
        self._last_wrist = None

    def detect(self, landmarks: list[Any], timestamp: float) -> set[str]:
        points = self._coerce_landmarks(landmarks)
        hand_size = max(
            self._distance(points[0], points[9]),
            self.settings.hand_size_floor,
        )
        fingers = {
            "index": self._finger_extended(points, 5, 6, 8),
            "middle": self._finger_extended(points, 9, 10, 12),
            "ring": self._finger_extended(points, 13, 14, 16),
            "pinky": self._finger_extended(points, 17, 18, 20),
        }
        thumb_extended = self._thumb_extended(points, hand_size)
        primitives: set[str] = set()

        if fingers["index"] and not any(
            fingers[name] for name in ("middle", "ring", "pinky")
        ):
            primitives.add("POINT")
        if fingers["index"] and fingers["middle"] and not (
            fingers["ring"] or fingers["pinky"]
        ):
            primitives.add("PEACE")
        if (
            fingers["index"]
            and fingers["middle"]
            and fingers["ring"]
            and not fingers["pinky"]
        ):
            primitives.add("THREE")
        if all(fingers.values()) and thumb_extended:
            primitives.add("OPEN")
        if not any(fingers.values()) and not thumb_extended:
            primitives.add("FIST")
        if fingers["index"] and thumb_extended and not any(
            fingers[name] for name in ("middle", "ring", "pinky")
        ):
            primitives.add("GUN")

        if self._normalized_distance(points[4], points[8], hand_size) <= (
            self.settings.pinch_threshold
        ):
            primitives.add("PINCH")
        if self._normalized_distance(points[4], points[12], hand_size) <= (
            self.settings.pinch_threshold
        ):
            primitives.add("PINCH_MID")
        if "PINCH" in primitives and all(
            fingers[name] for name in ("middle", "ring", "pinky")
        ):
            primitives.add("OK")
        if self._thumbs_up(points) and not any(fingers.values()):
            primitives.add("THUMBS_UP")

        primitives.update(self._detect_swipe(points[0], timestamp))
        return primitives

    @staticmethod
    def _coerce_landmarks(landmarks: list[Any]) -> list[LandmarkPoint]:
        if len(landmarks) != 21:
            raise ValueError("landmarks must contain 21 MediaPipe hand points")

        return [PrimitiveDetector._coerce_point(point) for point in landmarks]

    @staticmethod
    def _coerce_point(point: Any) -> LandmarkPoint:
        if all(hasattr(point, attr) for attr in ("x", "y")):
            x = getattr(point, "x")
            y = getattr(point, "y")
            z = getattr(point, "z", 0.0)
        else:
            try:
                x = point[0]
                y = point[1]
                z = point[2] if len(point) > 2 else 0.0
            except (TypeError, IndexError) as exc:
                raise ValueError("each landmark must expose x and y coordinates") from exc

        coords = (float(x), float(y), float(z))
        if not all(math.isfinite(value) for value in coords):
            raise ValueError("landmark coordinates must be finite")
        return LandmarkPoint(*coords)

    @staticmethod
    def _finger_extended(
        points: list[LandmarkPoint],
        mcp_index: int,
        pip_index: int,
        tip_index: int,
    ) -> bool:
        mcp = points[mcp_index]
        pip = points[pip_index]
        tip = points[tip_index]
        return tip.y < pip.y and pip.y < mcp.y

    @staticmethod
    def _thumb_extended(points: list[LandmarkPoint], hand_size: float) -> bool:
        finger_mcp_x = [points[index].x for index in (5, 9, 13, 17)]
        min_x = min(finger_mcp_x)
        max_x = max(finger_mcp_x)
        outside_margin = 0.20 * hand_size
        thumb_tip = points[4]
        return thumb_tip.x < min_x - outside_margin or thumb_tip.x > max_x + outside_margin

    @staticmethod
    def _thumbs_up(points: list[LandmarkPoint]) -> bool:
        return points[4].y < points[3].y < points[2].y

    @classmethod
    def _normalized_distance(
        cls,
        first: LandmarkPoint,
        second: LandmarkPoint,
        hand_size: float,
    ) -> float:
        return cls._distance(first, second) / hand_size

    @staticmethod
    def _distance(first: LandmarkPoint, second: LandmarkPoint) -> float:
        return math.hypot(first.x - second.x, first.y - second.y)

    def _detect_swipe(self, wrist: LandmarkPoint, timestamp: float) -> set[str]:
        swipes: set[str] = set()
        last = self._last_wrist
        self._last_wrist = (wrist.x, wrist.y, float(timestamp))
        if last is None:
            return swipes

        last_x, last_y, last_timestamp = last
        dt = float(timestamp) - last_timestamp
        if dt <= 0:
            return swipes

        dx = wrist.x - last_x
        dy = wrist.y - last_y
        abs_dx = abs(dx)
        abs_dy = abs(dy)
        if (
            abs_dx >= self.settings.swipe_distance
            and abs_dx >= abs_dy * self.settings.swipe_dominance
            and abs_dx / dt >= self.settings.swipe_velocity
        ):
            swipes.add("SWIPE_RIGHT" if dx > 0 else "SWIPE_LEFT")
        if (
            abs_dy >= self.settings.swipe_distance
            and abs_dy >= abs_dx * self.settings.swipe_dominance
            and abs_dy / dt >= self.settings.swipe_velocity
        ):
            swipes.add("SWIPE_DOWN" if dy > 0 else "SWIPE_UP")
        return swipes


class GestureRuntime:
    def __init__(self, config_path: str, hid: VirtualHIDDevice) -> None:
        self.config_path = config_path
        self.hid = hid
        self.detector = PrimitiveDetector()
        self.rules: list[GestureRule] = []
        self.current_mode = DEFAULT_MODE
        self.active = True
        self.last_fired_gesture: str | None = None
        self.cursor_landmark = DEFAULT_CURSOR_LANDMARK
        self._previous_primitives: set[str] = set()
        self._activation_history: list[tuple[str, float]] = []

    def load_config(self) -> None:
        with open(self.config_path, encoding="utf-8") as config_file:
            raw_config = yaml.safe_load(config_file) or {}

        parser = _ConfigParser(raw_config)
        parsed = parser.parse()
        self.rules = parsed.rules
        self.current_mode = parsed.default_mode
        self.active = parsed.active
        self.cursor_landmark = parsed.cursor_landmark
        self.detector = PrimitiveDetector(parsed.detector_settings)
        self.last_fired_gesture = None
        self._previous_primitives = set()
        self._activation_history = []

    def reload_config(self) -> None:
        self.load_config()

    def process_frame(self, landmarks: list[Any], timestamp: float) -> None:
        primitives = self.detector.detect(landmarks, timestamp)
        self.process_primitives(primitives, timestamp)

    def process_tracking_lost(self, timestamp: float) -> None:
        self.detector.reset()
        self.process_primitives(set(), timestamp)

    def process_primitives(self, primitives: set[str], timestamp: float) -> None:
        invalid = primitives - PRIMITIVE_NAMES
        if invalid:
            names = ", ".join(sorted(invalid))
            raise ValueError(f"unknown primitive detections: {names}")

        self._record_activations(primitives, timestamp)

        for gesture in self.rules:
            if self.current_mode not in gesture.modes:
                continue
            if not self.active and not gesture.has_action_type("toggle_active"):
                continue
            if timestamp < gesture.cooldown_until:
                gesture.state = "COOLDOWN"
                continue
            if gesture.state == "COOLDOWN":
                gesture.state = "IDLE"

            if self._rule_matches(gesture, primitives, timestamp):
                self._dispatch_rule(gesture, timestamp)

        self._previous_primitives = primitives

    def get_current_mode(self) -> str:
        return self.current_mode

    def _record_activations(self, primitives: set[str], timestamp: float) -> None:
        newly_active = primitives - self._previous_primitives
        for primitive in PRIMITIVE_ORDER:
            if primitive in newly_active:
                self._activation_history.append((primitive, timestamp))

        max_window_ms = max(
            (rule.sequence_window_ms for rule in self.rules if rule.trigger_type == "sequence"),
            default=DEFAULT_SEQUENCE_WINDOW_MS,
        )
        cutoff = timestamp - max_window_ms / 1000.0
        self._activation_history = [
            event for event in self._activation_history if event[1] >= cutoff
        ]

    def _rule_matches(
        self,
        gesture: GestureRule,
        primitives: set[str],
        timestamp: float,
    ) -> bool:
        if gesture.trigger_type == "sequence":
            return self._sequence_matches(gesture, timestamp)

        primitive = gesture.primitive
        if primitive is None:
            return False
        if gesture.release_primitive is not None:
            return self._release_rule_matches(gesture, primitives)

        is_active = primitive in primitives
        was_active = primitive in self._previous_primitives

        if gesture.trigger_type == "down":
            gesture.state = "CONFIRMED" if is_active and not was_active else "IDLE"
            return is_active and not was_active
        if gesture.trigger_type == "up":
            gesture.state = "CONFIRMED" if not is_active and was_active else "IDLE"
            return not is_active and was_active
        if gesture.trigger_type == "hold":
            return self._hold_matches(gesture, is_active, was_active, timestamp)

        gesture.state = "CONFIRMED" if is_active else "IDLE"
        return is_active

    def _release_rule_matches(
        self,
        gesture: GestureRule,
        primitives: set[str],
    ) -> bool:
        primitive = gesture.primitive
        release_primitive = gesture.release_primitive
        release_type = gesture.release_type
        if primitive is None or release_primitive is None or release_type is None:
            return False

        if not gesture.awaiting_release and self._primitive_event_matches(
            gesture.trigger_type,
            primitive,
            primitives,
        ):
            gesture.awaiting_release = True
            gesture.state = "DETECTING"
            return False

        if not gesture.awaiting_release:
            gesture.state = "IDLE"
            return False

        if self._primitive_event_matches(release_type, release_primitive, primitives):
            gesture.awaiting_release = False
            gesture.state = "CONFIRMED"
            return True

        gesture.state = "DETECTING"
        return False

    def _primitive_event_matches(
        self,
        trigger_type: str,
        primitive: str,
        primitives: set[str],
    ) -> bool:
        is_active = primitive in primitives
        was_active = primitive in self._previous_primitives
        if trigger_type == "down":
            return is_active and not was_active
        if trigger_type == "up":
            return not is_active and was_active
        if trigger_type == "active":
            return is_active
        raise GestureConfigError(f"release rules do not support {trigger_type} triggers")

    def _hold_matches(
        self,
        gesture: GestureRule,
        is_active: bool,
        was_active: bool,
        timestamp: float,
    ) -> bool:
        if not is_active:
            gesture.active_since = None
            gesture.hold_fired = False
            gesture.state = "IDLE"
            return False

        if not was_active or gesture.active_since is None:
            gesture.active_since = timestamp
            gesture.hold_fired = False

        elapsed_ms = (timestamp - gesture.active_since) * 1000.0
        if not gesture.hold_fired and elapsed_ms >= gesture.hold_ms:
            gesture.hold_fired = True
            gesture.state = "CONFIRMED"
            return True

        gesture.state = "DETECTING"
        return False

    def _sequence_matches(self, gesture: GestureRule, timestamp: float) -> bool:
        if not gesture.sequence:
            return False

        window_seconds = gesture.sequence_window_ms / 1000.0
        target_index = 0
        first_time: float | None = None
        for primitive, activated_at in self._activation_history:
            if primitive != gesture.sequence[target_index]:
                continue
            if first_time is None:
                first_time = activated_at
            target_index += 1
            if target_index == len(gesture.sequence):
                if timestamp - first_time <= window_seconds:
                    gesture.state = "CONFIRMED"
                    return True
                gesture.state = "IDLE"
                return False

        gesture.state = "DETECTING" if target_index else "IDLE"
        return False

    def _dispatch_rule(self, gesture: GestureRule, timestamp: float) -> None:
        for action in gesture.actions:
            self._dispatch_action(action)
        if gesture.trigger_type == "hold" and gesture.primitive and gesture.has_action_type(
            "mouse_down",
        ):
            self._cancel_waiting_releases(gesture.primitive, gesture)
        gesture.cooldown_until = timestamp + gesture.cooldown_ms / 1000.0
        if gesture.cooldown_ms > 0:
            gesture.state = "COOLDOWN"
        self.last_fired_gesture = gesture.name
        if gesture.trigger_type == "sequence":
            self._activation_history = []

    def _cancel_waiting_releases(self, primitive: str, source: GestureRule) -> None:
        for rule in self.rules:
            if rule is source:
                continue
            if rule.release_primitive == primitive and rule.awaiting_release:
                rule.awaiting_release = False
                rule.state = "IDLE"

    def _dispatch_action(self, action: GestureAction) -> None:
        if action.type == "click":
            button = action.params["button"]
            self.hid.click(button, True)
            self.hid.click(button, False)
            return
        if action.type == "mouse_down":
            self.hid.click(action.params["button"], True)
            return
        if action.type == "mouse_up":
            self.hid.click(action.params["button"], False)
            return
        if action.type == "key":
            self._dispatch_key(action.params["combo"])
            return
        if action.type == "shell":
            command = action.params["command"]
            if isinstance(command, str):
                subprocess.Popen(command, shell=True)
            else:
                subprocess.Popen(command)
            return
        if action.type == "switch_mode":
            self.current_mode = action.params["mode"]
            return
        if action.type == "toggle_active":
            self.active = not self.active
            return
        if action.type == "set_cursor_landmark":
            self.cursor_landmark = action.params["landmark"]
            return

        raise GestureConfigError(f"unknown action type: {action.type}")

    def _dispatch_key(self, combo: str) -> None:
        modifiers, key_kind, usage = parse_key_combo(combo)
        if key_kind == "consumer":
            self.hid.consumer_key(usage, True)
            self.hid.consumer_key(usage, False)
            return

        for modifier in modifiers:
            self.hid.key(modifier, True)
        self.hid.key(usage, True)
        self.hid.key(usage, False)
        for modifier in reversed(modifiers):
            self.hid.key(modifier, False)


@dataclass(frozen=True)
class _ParsedConfig:
    default_mode: str
    active: bool
    cursor_landmark: int
    detector_settings: DetectorSettings
    rules: list[GestureRule]


class _ConfigParser:
    def __init__(self, raw_config: Any) -> None:
        if not isinstance(raw_config, dict):
            raise GestureConfigError("configuration root must be a mapping")
        self.raw_config = raw_config
        self.settings = self._mapping(raw_config.get("settings", {}), "settings")
        self.modes = self._parse_modes(raw_config.get("modes"))

    def parse(self) -> _ParsedConfig:
        default_mode = self._string(
            self.settings.get("default_mode", self.modes[0]),
            "settings.default_mode",
        )
        if default_mode not in self.modes:
            raise GestureConfigError(f"unknown mode in settings.default_mode: {default_mode}")

        cursor_landmark = self._landmark_index(
            self.settings.get("cursor_landmark", DEFAULT_CURSOR_LANDMARK),
            "settings.cursor_landmark",
        )
        default_cooldown_ms = self._non_negative_int(
            self.settings.get("cooldown_ms", DEFAULT_COOLDOWN_MS),
            "settings.cooldown_ms",
        )
        default_hold_ms = self._positive_int(
            self.settings.get("hold_ms", DEFAULT_HOLD_MS),
            "settings.hold_ms",
        )
        default_sequence_window_ms = self._positive_int(
            self.settings.get("sequence_window_ms", DEFAULT_SEQUENCE_WINDOW_MS),
            "settings.sequence_window_ms",
        )
        detector_settings = self._parse_detector_settings()
        rules = self._parse_rules(
            default_cooldown_ms,
            default_hold_ms,
            default_sequence_window_ms,
        )
        return _ParsedConfig(
            default_mode=default_mode,
            active=self._bool(self.settings.get("active", True), "settings.active"),
            cursor_landmark=cursor_landmark,
            detector_settings=detector_settings,
            rules=rules,
        )

    def _parse_modes(self, raw_modes: Any) -> tuple[str, ...]:
        if raw_modes is None:
            return (DEFAULT_MODE,)
        if not isinstance(raw_modes, list) or not raw_modes:
            raise GestureConfigError("modes must be a non-empty list")

        modes: list[str] = []
        for index, mode in enumerate(raw_modes):
            if isinstance(mode, dict):
                name = self._string(mode.get("name"), f"modes[{index}].name")
            else:
                name = self._string(mode, f"modes[{index}]")
            if not name:
                raise GestureConfigError(f"modes[{index}] must not be empty")
            if name in modes:
                raise GestureConfigError(f"duplicate mode: {name}")
            modes.append(name)
        return tuple(modes)

    def _parse_detector_settings(self) -> DetectorSettings:
        detector = self._mapping(self.settings.get("detector", {}), "settings.detector")
        return DetectorSettings(
            pinch_threshold=self._positive_float(
                detector.get("pinch_threshold", DEFAULT_PINCH_THRESHOLD),
                "settings.detector.pinch_threshold",
            ),
            swipe_velocity=self._positive_float(
                detector.get("swipe_velocity", DEFAULT_SWIPE_VELOCITY),
                "settings.detector.swipe_velocity",
            ),
            swipe_distance=self._positive_float(
                detector.get("swipe_distance", DEFAULT_SWIPE_DISTANCE),
                "settings.detector.swipe_distance",
            ),
            swipe_dominance=self._positive_float(
                detector.get("swipe_dominance", DEFAULT_SWIPE_DOMINANCE),
                "settings.detector.swipe_dominance",
            ),
            hand_size_floor=self._positive_float(
                detector.get("hand_size_floor", SAFE_HAND_SIZE_FLOOR),
                "settings.detector.hand_size_floor",
            ),
        )

    def _parse_rules(
        self,
        default_cooldown_ms: int,
        default_hold_ms: int,
        default_sequence_window_ms: int,
    ) -> list[GestureRule]:
        raw_gestures = self.raw_config.get("gestures", [])
        if not isinstance(raw_gestures, list):
            raise GestureConfigError("gestures must be a list")

        rules: list[GestureRule] = []
        names: set[str] = set()
        for index, raw_rule in enumerate(raw_gestures):
            rule_path = f"gestures[{index}]"
            data = self._mapping(raw_rule, rule_path)
            name = self._string(data.get("name"), f"{rule_path}.name")
            if not name:
                raise GestureConfigError(f"gesture name at {rule_path}.name must not be empty")
            if name in names:
                raise GestureConfigError(f"duplicate gesture name: {name}")
            names.add(name)

            trigger_type, primitive, sequence, sequence_window_ms = self._parse_trigger(
                data.get("trigger"),
                rule_path,
                self._positive_int(
                    data.get("sequence_window_ms", default_sequence_window_ms),
                    f"{rule_path}.sequence_window_ms",
                ),
            )
            release_type, release_primitive = self._parse_release(
                data.get("release"),
                rule_path,
                trigger_type,
                primitive,
            )
            actions = self._parse_actions(data, rule_path)
            rules.append(
                GestureRule(
                    name=name,
                    modes=frozenset(self._parse_rule_modes(data, rule_path)),
                    trigger_type=trigger_type,
                    primitive=primitive,
                    release_type=release_type,
                    release_primitive=release_primitive,
                    sequence=sequence,
                    actions=actions,
                    cooldown_ms=self._non_negative_int(
                        data.get("cooldown_ms", default_cooldown_ms),
                        f"{rule_path}.cooldown_ms",
                    ),
                    hold_ms=self._positive_int(
                        data.get("hold_ms", default_hold_ms),
                        f"{rule_path}.hold_ms",
                    ),
                    sequence_window_ms=sequence_window_ms,
                ),
            )
        return rules

    def _parse_trigger(
        self,
        raw_trigger: Any,
        rule_path: str,
        default_sequence_window_ms: int,
    ) -> tuple[str, str | None, tuple[str, ...], int]:
        if isinstance(raw_trigger, str):
            primitive, suffix = self._parse_trigger_string(raw_trigger, rule_path)
            return suffix or "active", primitive, (), default_sequence_window_ms

        if isinstance(raw_trigger, dict):
            sequence = raw_trigger.get("sequence")
            if sequence is None:
                raise GestureConfigError(f"{rule_path}.trigger sequence is required")
            primitives = self._parse_sequence_primitives(
                sequence,
                f"{rule_path}.trigger.sequence",
            )
            window_ms = self._positive_int(
                raw_trigger.get("window_ms", default_sequence_window_ms),
                f"{rule_path}.trigger.window_ms",
            )
            return "sequence", None, primitives, window_ms

        if isinstance(raw_trigger, list):
            primitives = self._parse_sequence_primitives(
                raw_trigger,
                f"{rule_path}.trigger",
            )
            return "sequence", None, primitives, default_sequence_window_ms

        raise GestureConfigError(f"{rule_path}.trigger must be a string or sequence mapping")

    def _parse_release(
        self,
        raw_release: Any,
        rule_path: str,
        trigger_type: str,
        trigger_primitive: str | None,
    ) -> tuple[str | None, str | None]:
        if raw_release is None:
            return None, None
        if trigger_type == "sequence" or trigger_primitive is None:
            raise GestureConfigError(f"{rule_path}.release cannot be used with sequences")
        if trigger_type == "hold":
            raise GestureConfigError(f"{rule_path}.release cannot be used with hold triggers")

        if not isinstance(raw_release, str):
            raise GestureConfigError(f"{rule_path}.release must be a trigger string")

        release_primitive, release_suffix = self._parse_trigger_string(
            raw_release,
            f"{rule_path}.release",
        )
        release_type = release_suffix or "up"
        if release_type != "up":
            raise GestureConfigError(f"{rule_path}.release must use an :up trigger")
        if release_primitive != trigger_primitive:
            raise GestureConfigError(
                f"{rule_path}.release must use the same primitive as trigger",
            )
        return release_type, release_primitive

    def _parse_sequence_primitives(
        self,
        raw_sequence: Any,
        path: str,
    ) -> tuple[str, ...]:
        if not isinstance(raw_sequence, list) or len(raw_sequence) < 2:
            raise GestureConfigError(f"{path} must contain at least two primitives")
        return tuple(
            self._primitive_name(value, f"{path}[{index}]")
            for index, value in enumerate(raw_sequence)
        )

    def _parse_trigger_string(
        self,
        raw_trigger: str,
        rule_path: str,
    ) -> tuple[str, str | None]:
        parts = raw_trigger.split(":")
        if len(parts) > 2:
            raise GestureConfigError(f"invalid trigger syntax at {rule_path}.trigger")

        primitive = self._primitive_name(parts[0], f"{rule_path}.trigger")
        suffix = None
        if len(parts) == 2:
            suffix = parts[1].lower()
            if suffix not in TRIGGER_SUFFIXES:
                raise GestureConfigError(f"unknown trigger suffix: {suffix}")
        return primitive, suffix

    def _parse_rule_modes(self, data: dict[str, Any], rule_path: str) -> tuple[str, ...]:
        if "mode" in data and "modes" in data:
            raise GestureConfigError(f"{rule_path} must use either mode or modes, not both")
        raw_modes = data.get("modes", data.get("mode"))
        if raw_modes is None:
            return self.modes
        if isinstance(raw_modes, str):
            modes = (raw_modes,)
        elif isinstance(raw_modes, list) and raw_modes:
            modes = tuple(self._string(mode, f"{rule_path}.modes") for mode in raw_modes)
        else:
            raise GestureConfigError(f"{rule_path}.mode must be a mode name or list")

        for mode in modes:
            if mode not in self.modes:
                raise GestureConfigError(f"unknown mode for {rule_path}: {mode}")
        return modes

    def _parse_actions(
        self,
        data: dict[str, Any],
        rule_path: str,
    ) -> tuple[GestureAction, ...]:
        if "action" in data and "actions" in data:
            raise GestureConfigError(f"{rule_path} must use either action or actions, not both")

        raw_actions = data.get("actions", data.get("action"))
        if raw_actions is None:
            raise GestureConfigError(f"{rule_path}.action is required")
        if isinstance(raw_actions, dict):
            action_items = [raw_actions]
        elif isinstance(raw_actions, list) and raw_actions:
            action_items = raw_actions
        else:
            raise GestureConfigError(f"{rule_path}.action must be a mapping or non-empty list")

        return tuple(
            self._parse_action(action, f"{rule_path}.actions[{index}]")
            for index, action in enumerate(action_items)
        )

    def _parse_action(self, raw_action: Any, action_path: str) -> GestureAction:
        data = self._mapping(raw_action, action_path)
        action_type = self._string(data.get("type"), f"{action_path}.type")
        if action_type not in ACTION_TYPES:
            raise GestureConfigError(f"unknown action type: {action_type}")

        if action_type in {"click", "mouse_down", "mouse_up"}:
            button = str(data.get("button", "left")).lower()
            if button not in BUTTON_NAMES:
                raise GestureConfigError(f"{action_path}.button must be left, right, or middle")
            return GestureAction(action_type, {"button": button})

        if action_type == "key":
            combo = self._string(
                data.get("combo", data.get("key")),
                f"{action_path}.combo",
            )
            parse_key_combo(combo)
            return GestureAction(action_type, {"combo": combo})

        if action_type == "shell":
            command = data.get("command", data.get("cmd"))
            if isinstance(command, str):
                if not command:
                    raise GestureConfigError(f"{action_path}.command must not be empty")
                return GestureAction(action_type, {"command": command})
            if isinstance(command, list) and command and all(
                isinstance(part, str) and part for part in command
            ):
                return GestureAction(action_type, {"command": command})
            raise GestureConfigError(
                f"{action_path}.command must be a string or non-empty string list",
            )

        if action_type == "switch_mode":
            mode = self._string(
                data.get("mode", data.get("target")),
                f"{action_path}.mode",
            )
            if mode not in self.modes:
                raise GestureConfigError(f"unknown mode in {action_path}.mode: {mode}")
            return GestureAction(action_type, {"mode": mode})

        if action_type == "toggle_active":
            return GestureAction(action_type, {})

        if action_type == "set_cursor_landmark":
            landmark = self._landmark_index(
                data.get("landmark", data.get("index")),
                f"{action_path}.landmark",
            )
            return GestureAction(action_type, {"landmark": landmark})

        raise GestureConfigError(f"unknown action type: {action_type}")

    def _primitive_name(self, raw_value: Any, path: str) -> str:
        primitive = self._string(raw_value, path).upper()
        if primitive not in PRIMITIVE_NAMES:
            raise GestureConfigError(f"unknown primitive at {path}: {primitive}")
        return primitive

    @staticmethod
    def _mapping(raw_value: Any, path: str) -> dict[str, Any]:
        if not isinstance(raw_value, dict):
            raise GestureConfigError(f"{path} must be a mapping")
        return raw_value

    @staticmethod
    def _string(raw_value: Any, path: str) -> str:
        if not isinstance(raw_value, str):
            raise GestureConfigError(f"{path} must be a string")
        return raw_value.strip()

    @staticmethod
    def _landmark_index(raw_value: Any, path: str) -> int:
        if not isinstance(raw_value, int) or isinstance(raw_value, bool):
            raise GestureConfigError(f"{path} must be a landmark index")
        if raw_value < 0 or raw_value > 20:
            raise GestureConfigError(f"{path} must be between 0 and 20")
        return raw_value

    @staticmethod
    def _non_negative_int(raw_value: Any, path: str) -> int:
        if not isinstance(raw_value, int) or isinstance(raw_value, bool):
            raise GestureConfigError(f"{path} must be an integer")
        if raw_value < 0:
            raise GestureConfigError(f"{path} must be non-negative")
        return raw_value

    @staticmethod
    def _positive_int(raw_value: Any, path: str) -> int:
        if not isinstance(raw_value, int) or isinstance(raw_value, bool):
            raise GestureConfigError(f"{path} must be an integer")
        if raw_value <= 0:
            raise GestureConfigError(f"{path} must be positive")
        return raw_value

    @staticmethod
    def _positive_float(raw_value: Any, path: str) -> float:
        if not isinstance(raw_value, int | float) or isinstance(raw_value, bool):
            raise GestureConfigError(f"{path} must be a number")
        value = float(raw_value)
        if not math.isfinite(value) or value <= 0:
            raise GestureConfigError(f"{path} must be a positive finite number")
        return value

    @staticmethod
    def _bool(raw_value: Any, path: str) -> bool:
        if not isinstance(raw_value, bool):
            raise GestureConfigError(f"{path} must be a boolean")
        return raw_value


def parse_key_combo(combo: str) -> tuple[tuple[int, ...], str, str | int]:
    parts = [
        part.strip().lower().replace("-", "_")
        for part in re.split(r"[+,\s]+", combo)
        if part.strip()
    ]
    if not parts:
        raise GestureConfigError("key combo must not be empty")

    modifiers: list[int] = []
    key: tuple[str, str | int] | None = None
    for part in parts:
        if part in MODIFIER_USAGES:
            modifiers.append(MODIFIER_USAGES[part])
            continue
        if part in CONSUMER_ALIASES:
            next_key = ("consumer", CONSUMER_ALIASES[part])
        elif part in KEY_USAGES:
            next_key = ("keyboard", KEY_USAGES[part])
        else:
            raise GestureConfigError(f"unknown key name: {part}")

        if key is not None:
            raise GestureConfigError("key combo may contain only one non-modifier key")
        key = next_key

    if key is None:
        raise GestureConfigError("key combo must contain a key")
    if key[0] == "consumer" and modifiers:
        raise GestureConfigError("media key combos must not include keyboard modifiers")

    return tuple(modifiers), key[0], key[1]


__all__ = [
    "DetectorSettings",
    "GestureAction",
    "GestureConfigError",
    "GestureRule",
    "GestureRuntime",
    "PrimitiveDetector",
    "parse_key_combo",
]
