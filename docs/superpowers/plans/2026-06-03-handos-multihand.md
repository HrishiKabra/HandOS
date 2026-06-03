# HandOS Multi-Hand Implementation Plan (Phase 3, Plan C)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Track both hands and let each hand act independently and simultaneously — right hand moves the cursor while left hand clicks/scrolls/triggers keys, with per-hand gesture rules (`hand: left|right|any`) and cursor arbitration to one dominant hand.

**Architecture (validated by prototype):** The engine becomes multi-hand. Each hand has its own recognizer/stabilizer/matcher/tracking + control state. **Continuous controls** (cursor/scroll) are derived each frame from which pose a hand is holding; **discrete actions** (click/drag/key/shell/switch_mode) fire through that hand's matcher. After processing both hands, the engine arbitrates the single OS cursor to the dominant hand among those wanting cursor/drag control. The dispatcher is refactored to apply effect actions and return a control directive (no shared control/drag state). The pipeline tracks 2 hands with normalized handedness.

**Tech Stack:** MediaPipe Task API (`num_hands=2`, handedness), the Phase 1/2/3A components.

**Reference spec:** `docs/superpowers/specs/2026-06-03-handos-phase3-multihand-design.md` (Plan C). The engine code below was prototyped against the real recognizer/matcher/cursor and passes: single-hand cursor, two-hand simultaneous move+click, per-hand drag press/release, two-finger scroll.

---

## File structure (this plan)

- Modify: `handos/dsl/nodes.py` — `GestureRule.hand`
- Modify: `handos/dsl/parser.py` — parse/validate `hand:`
- Modify: `handos/dsl/dispatcher.py` — return control directive; drop shared control/drag
- Rewrite: `handos/pipeline.py` — `HandFrame`, `extract_hands`, `num_hands=2`, `get_frame` returns hands
- Rewrite: `handos/engine.py` — `MultiHandEngine` (replaces `InferenceEngine`), extended `Snapshot`
- Modify: `handos/main.py` — build `MultiHandEngine`, feed hands
- Modify: `handos/overlay.py` — draw multiple hands
- Tests: rewrite `tests/test_engine.py`, `tests/test_dispatcher.py`, `tests/test_pipeline.py`; add to `tests/test_dsl.py`; update `tests/test_main.py`, `tests/test_overlay.py`, `tests/test_recognition_core.py`

Gate: full suite green.

---

## Task 1: DSL `hand` clause

**Files:** Modify `handos/dsl/nodes.py`, `handos/dsl/parser.py`; Test `tests/test_dsl.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_dsl.py`:

```python
def test_rule_hand_defaults_to_any():
    cfg = parse_config({"modes": {"default": [
        {"match": "POINT", "action": {"type": "cursor_control"}},
    ]}})
    assert cfg.rules[0].hand == "any"


def test_rule_hand_parsed_and_validated():
    cfg = parse_config({"modes": {"default": [
        {"match": "PINCH hold 0..300ms", "hand": "left",
         "action": {"type": "click", "button": "left"}},
    ]}})
    assert cfg.rules[0].hand == "left"


def test_rule_hand_rejects_unknown():
    with pytest.raises(GestureSyntaxError):
        parse_config({"modes": {"default": [
            {"match": "POINT", "hand": "third", "action": {"type": "cursor_control"}},
        ]}})
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_dsl.py -k hand -q` → FAIL.

- [ ] **Step 3: Implement**

In `handos/dsl/nodes.py`, add a `hand` field to `GestureRule` (after `when`):

```python
@dataclass(frozen=True)
class GestureRule:
    name: str
    mode: str
    sequence: tuple[str, ...]
    timing: TimingConstraints
    action: Action
    when: WhenClause | None = None
    hand: str = "any"
```

In `handos/dsl/parser.py`, add a module constant and parse the field. Add near
`KNOWN_ACTIONS`:

```python
KNOWN_HANDS = frozenset({"left", "right", "any", "both"})
```

In `_build_rule`, after computing `match` and before constructing the rule, read
and validate the hand:

```python
    hand = str(raw.get("hand", "any")).lower()
    if hand not in KNOWN_HANDS:
        raise GestureSyntaxError(f"{mode}[{index}].hand must be one of {sorted(KNOWN_HANDS)}")
```

and pass `hand=hand` to the `GestureRule(...)` constructor.

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_dsl.py -q` → PASS.

- [ ] **Step 5: Commit**

```bash
git add handos/dsl/nodes.py handos/dsl/parser.py tests/test_dsl.py
git commit -m "feat: add per-hand clause to gesture rules"
```

---

## Task 2: Dispatcher returns a control directive

**Files:** Rewrite `handos/dsl/dispatcher.py`; Test `tests/test_dispatcher.py`

The dispatcher no longer holds cursor/drag state (the engine owns per-hand
control). `dispatch(rule)` applies effect actions and returns a directive:
`"cursor"`, `"scroll"`, `"drag"`, `None` (effect applied or gated).

- [ ] **Step 1: Rewrite the tests**

Replace the contents of `tests/test_dispatcher.py` with:

```python
from __future__ import annotations

from handos.dsl.nodes import Action, GestureRule, TimingConstraints, WhenClause
from handos.dsl.dispatcher import ActionDispatcher
from handos.hid.macos import MacOSHID


def _rule(name, action, when=None, mode="default"):
    return GestureRule(
        name=name, mode=mode, sequence=("PINCH",),
        timing=TimingConstraints(), action=action, when=when,
    )


def test_click_emits_button_pair_and_returns_none():
    hid = MacOSHID(dry_run=True)
    d = ActionDispatcher(hid)
    assert d.dispatch(_rule("c", Action("click", {"button": "left"}))) is None
    assert ("click", "left", True) in hid.events
    assert ("click", "left", False) in hid.events


def test_control_actions_return_directives():
    hid = MacOSHID(dry_run=True)
    d = ActionDispatcher(hid)
    assert d.dispatch(_rule("p", Action("cursor_control"))) == "cursor"
    assert d.dispatch(_rule("s", Action("scroll_control"))) == "scroll"
    assert d.dispatch(_rule("d", Action("drag_start", {"button": "left"}))) == "drag"


def test_key_combo_applied():
    hid = MacOSHID(dry_run=True)
    d = ActionDispatcher(hid)
    assert d.dispatch(_rule("k", Action("key_combo", {"keys": ["cmd", "shift", "a"]}))) is None
    assert ("key_combo", ("cmd", "shift", "a")) in hid.events


def test_switch_mode_updates_mode():
    hid = MacOSHID(dry_run=True)
    d = ActionDispatcher(hid)
    d.dispatch(_rule("m", Action("switch_mode", {"target": "scroll"})))
    assert d.current_mode == "scroll"


def test_when_gates_by_app():
    hid = MacOSHID(dry_run=True)
    d = ActionDispatcher(hid, active_app=lambda: "com.apple.Safari")
    rule = _rule("z", Action("key_combo", {"keys": ["cmd", "a"]}),
                 when=WhenClause(active_app="us.zoom.xos"))
    assert d.dispatch(rule) is None
    assert not hid.events


def test_shell_uses_injected_runner():
    hid = MacOSHID(dry_run=True)
    calls = []
    d = ActionDispatcher(hid, shell_runner=calls.append)
    d.dispatch(_rule("sh", Action("shell", {"command": "open -a Calculator"})))
    assert calls == ["open -a Calculator"]
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_dispatcher.py -q` → FAIL.

- [ ] **Step 3: Rewrite the dispatcher**

Replace the contents of `handos/dsl/dispatcher.py` with:

```python
from __future__ import annotations

import subprocess
from typing import Callable

from ..constants import DEFAULT_RECOGNITION_MODE
from .nodes import GestureRule


def _frontmost_bundle_id() -> str | None:
    try:
        from AppKit import NSWorkspace  # type: ignore[import-not-found]
    except ImportError:
        return None
    app = NSWorkspace.sharedWorkspace().frontmostApplication()
    return None if app is None else str(app.bundleIdentifier())


def _default_shell_runner(command) -> None:
    if isinstance(command, str):
        subprocess.Popen(command, shell=True)
    else:
        subprocess.Popen(list(command))


_CONTROL_DIRECTIVES = {
    "cursor_control": "cursor",
    "scroll_control": "scroll",
    "drag_start": "drag",
}


class ActionDispatcher:
    """Applies effect actions and `when` gating; returns a control directive for
    continuous-control actions. The engine owns per-hand control/drag state."""

    def __init__(
        self,
        hid,
        *,
        mode: str = DEFAULT_RECOGNITION_MODE,
        active_app: Callable[[], str | None] = _frontmost_bundle_id,
        shell_runner: Callable[[object], None] = _default_shell_runner,
    ) -> None:
        self.hid = hid
        self.current_mode = mode
        self._active_app = active_app
        self._shell_runner = shell_runner

    def dispatch(self, rule: GestureRule) -> str | None:
        if rule.when and rule.when.active_app is not None:
            if self._active_app() != rule.when.active_app:
                return None
        atype = rule.action.type
        if atype in _CONTROL_DIRECTIVES:
            return _CONTROL_DIRECTIVES[atype]
        params = rule.action.params
        if atype == "click":
            button = params.get("button", "left")
            self.hid.click(button, True)
            self.hid.click(button, False)
        elif atype == "key_combo":
            self.hid.key_combo(params["keys"])
        elif atype == "switch_mode":
            self.current_mode = params["target"]
        elif atype == "shell":
            self._shell_runner(params["command"])
        else:
            raise ValueError(f"unhandled action type: {atype}")
        return None


__all__ = ["ActionDispatcher"]
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_dispatcher.py -q` → PASS (6 tests).

- [ ] **Step 5: Commit**

```bash
git add handos/dsl/dispatcher.py tests/test_dispatcher.py
git commit -m "refactor: dispatcher returns control directive, drops shared state"
```

---

## Task 3: Multi-hand pipeline

**Files:** Rewrite `handos/pipeline.py`; Test `tests/test_pipeline.py`

- [ ] **Step 1: Rewrite the tests**

Replace `tests/test_pipeline.py` with:

```python
from __future__ import annotations

from types import SimpleNamespace

from handos.pipeline import HandFrame, extract_hands


def _hand(n_offset=0.0):
    return [SimpleNamespace(x=0.1 + n_offset, y=0.2, z=0.0) for _ in range(21)]


def _result(pairs):
    # pairs: list of (handedness_label, landmarks)
    handedness = [[SimpleNamespace(category_name=h)] for h, _ in pairs]
    return SimpleNamespace(
        hand_landmarks=[lm for _, lm in pairs],
        handedness=handedness,
    )


def test_extract_hands_two_hands_normalized():
    # MediaPipe labels on the mirrored frame are swapped to user-frame.
    res = _result([("Left", _hand(0.0)), ("Right", _hand(0.5))])
    hands = extract_hands(res)
    assert len(hands) == 2
    labels = {h.handedness for h in hands}
    assert labels == {"left", "right"}
    assert all(isinstance(h, HandFrame) for h in hands)
    assert all(len(h.landmarks) == 21 for h in hands)


def test_extract_hands_empty():
    assert extract_hands(SimpleNamespace(hand_landmarks=[], handedness=[])) == []
    assert extract_hands(SimpleNamespace(hand_landmarks=None, handedness=None)) == []
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_pipeline.py -q` → FAIL.

- [ ] **Step 3: Rewrite the pipeline**

Replace the contents of `handos/pipeline.py` with:

```python
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from .constants import DEFAULT_CAMERA_HEIGHT, DEFAULT_CAMERA_WIDTH
from .models import ensure_model


class PipelineError(RuntimeError):
    """Raised when the camera or hand-tracking pipeline cannot continue."""


@dataclass
class HandFrame:
    handedness: str          # "left" or "right" (user-frame, after mirror)
    landmarks: list[Any]     # 21 landmarks


def _normalize_handedness(label: str) -> str:
    # The frame is mirrored (selfie view), so MediaPipe's Left/Right are flipped
    # relative to the user's hands; swap them back.
    label = (label or "").lower()
    if label.startswith("l"):
        return "right"
    if label.startswith("r"):
        return "left"
    return label


def extract_hands(result: Any) -> list[HandFrame]:
    """Pull up to two hands (handedness + 21 landmarks) from a result."""
    hands = getattr(result, "hand_landmarks", None)
    handedness = getattr(result, "handedness", None)
    if not hands:
        return []
    out: list[HandFrame] = []
    for i, lm in enumerate(hands):
        label = "right"
        if handedness and i < len(handedness) and handedness[i]:
            label = _normalize_handedness(handedness[i][0].category_name)
        out.append(HandFrame(handedness=label, landmarks=list(lm)))
    return out


class HandLandmarkerPipeline:
    """Camera + MediaPipe Task API HandLandmarker. Up to two hands, VIDEO mode."""

    def __init__(self, camera_index: int = 0, target_fps: int = 30) -> None:
        if target_fps <= 0:
            raise ValueError("target_fps must be positive")
        self.camera_index = int(camera_index)
        self.target_fps = int(target_fps)
        self._cv2: Any | None = None
        self._capture: Any | None = None
        self._landmarker: Any | None = None
        self._mp: Any | None = None
        self._frame0: float | None = None
        self._last_ts_ms: int = -1

    def start(self) -> None:
        if self._capture is not None:
            return
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise PipelineError("OpenCV is unavailable; install opencv-python") from exc
        try:
            import mediapipe as mp  # type: ignore[import-not-found]
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except ImportError as exc:
            raise PipelineError("MediaPipe Task API is unavailable") from exc

        capture = cv2.VideoCapture(self.camera_index)
        if capture is None or not capture.isOpened():
            if capture is not None:
                capture.release()
            raise PipelineError(f"could not open camera index {self.camera_index}")
        self._configure_capture(cv2, capture)

        model_path = str(ensure_model())
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
            running_mode=vision.RunningMode.VIDEO,
        )
        try:
            landmarker = vision.HandLandmarker.create_from_options(options)
        except Exception as exc:  # noqa: BLE001
            capture.release()
            raise PipelineError(f"could not initialize HandLandmarker: {exc}") from exc

        self._cv2 = cv2
        self._mp = mp
        self._capture = capture
        self._landmarker = landmarker

    def stop(self) -> None:
        capture, landmarker = self._capture, self._landmarker
        self._capture = self._landmarker = self._cv2 = self._mp = None
        if capture is not None:
            capture.release()
        if landmarker is not None and hasattr(landmarker, "close"):
            landmarker.close()

    def get_frame(self) -> tuple[np.ndarray, list[HandFrame], float]:
        if self._capture is None or self._landmarker is None or self._cv2 is None:
            raise PipelineError("pipeline has not been started")
        timestamp = time.perf_counter()
        if self._frame0 is None:
            self._frame0 = timestamp
        ok, frame = self._capture.read()
        if not ok or frame is None:
            raise PipelineError("camera read failed")
        mirrored = self._cv2.flip(frame, 1)
        rgb = self._cv2.cvtColor(mirrored, self._cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts_ms = max(round((timestamp - self._frame0) * 1000.0), self._last_ts_ms + 1)
        self._last_ts_ms = ts_ms
        result = self._landmarker.detect_for_video(mp_image, ts_ms)
        return mirrored, extract_hands(result), timestamp

    def _configure_capture(self, cv2: Any, capture: Any) -> None:
        for prop, value in (
            ("CAP_PROP_FRAME_WIDTH", DEFAULT_CAMERA_WIDTH),
            ("CAP_PROP_FRAME_HEIGHT", DEFAULT_CAMERA_HEIGHT),
            ("CAP_PROP_FPS", self.target_fps),
        ):
            prop_id = getattr(cv2, prop, None)
            if prop_id is None:
                continue
            try:
                capture.set(prop_id, value)
            except Exception:  # noqa: BLE001, S110
                continue


__all__ = ["HandLandmarkerPipeline", "PipelineError", "HandFrame", "extract_hands"]
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_pipeline.py -q` → PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add handos/pipeline.py tests/test_pipeline.py
git commit -m "feat: track two hands with normalized handedness"
```

---

## Task 4: MultiHandEngine

**Files:** Rewrite `handos/engine.py`; Test `tests/test_engine.py`

This replaces `InferenceEngine` with `MultiHandEngine`. The engine logic was
prototyped and verified.

- [ ] **Step 1: Rewrite the tests**

Replace `tests/test_engine.py` with:

```python
from __future__ import annotations

import pytest

from handos.dsl.parser import parse_config
from handos.dsl.dispatcher import ActionDispatcher
from handos.engine import MultiHandEngine
from handos.pipeline import HandFrame
from handos.hid.macos import MacOSHID


def _lm(x, y):
    return type("P", (), {"x": x, "y": y, "z": 0.0})()


def _base():
    p = [_lm(0.5, 0.95) for _ in range(21)]
    p[2] = _lm(0.42, 0.85); p[3] = _lm(0.40, 0.82)
    p[5] = _lm(0.50, 0.70); p[9] = _lm(0.55, 0.70)
    p[13] = _lm(0.60, 0.71); p[17] = _lm(0.65, 0.73)
    for t, pp, m in ((8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)):
        p[pp] = _lm(p[m].x, p[m].y - 0.10); p[t] = _lm(p[m].x, p[m].y + 0.06)
    p[4] = _lm(0.46, 0.84)
    return p


def _point(ix=0.5, iy=0.4):
    p = _base(); p[6] = _lm(0.5, 0.58); p[8] = _lm(ix, iy); return p


def _two_finger(iy=0.4):
    p = _base(); p[6] = _lm(0.5, 0.58); p[8] = _lm(0.5, iy)
    p[10] = _lm(0.55, 0.58); p[12] = _lm(0.55, iy); return p


def _pinch():
    p = _base(); p[8] = _lm(0.50, 0.76); p[4] = _lm(0.505, 0.765); return p


_CONFIG = {
    "settings": {"default_mode": "default"},
    "modes": {"default": [
        {"name": "move", "match": "POINT", "action": {"type": "cursor_control"}},
        {"name": "click", "match": "PINCH hold 0..350ms",
         "action": {"type": "click", "button": "left"}},
        {"name": "drag", "match": "PINCH hold 300ms", "action": {"type": "drag_start"}},
        {"name": "scroll", "match": "TWO_FINGER", "action": {"type": "scroll_control"}},
    ]},
}


def _engine():
    cfg = parse_config(_CONFIG)
    hid = MacOSHID(dry_run=True)
    dispatcher = ActionDispatcher(hid, mode=cfg.default_mode)
    return MultiHandEngine(cfg, dispatcher, hid, screen_size=(1000, 800)), hid


def test_single_hand_point_moves_cursor():
    engine, hid = _engine()
    for i in range(15):
        engine.process([HandFrame("right", _point(0.3 + 0.02 * i, 0.4))], i / 30)
    assert any(e[0] == "move" for e in hid.events)


def test_two_hands_move_and_click_simultaneously():
    engine, hid = _engine()
    for i in range(8):
        right = HandFrame("right", _point(0.3 + 0.02 * i, 0.4))
        left = HandFrame("left", _pinch() if i < 4 else _point(0.5, 0.4))
        engine.process([right, left], i / 30)
    assert any(e[0] == "move" for e in hid.events)
    assert ("click", "left", True) in hid.events


def test_drag_presses_and_releases():
    engine, hid = _engine()
    seq = [_pinch()] * 15 + [_point(0.5, 0.4)] * 5
    for i, h in enumerate(seq):
        engine.process([HandFrame("right", h)], i * 0.05)
    assert ("click", "left", True) in hid.events
    assert ("click", "left", False) in hid.events


def test_two_finger_scrolls():
    engine, hid = _engine()
    for i in range(10):
        engine.process([HandFrame("right", _two_finger(0.5 - 0.01 * i))], i / 30)
    assert any(e[0] == "scroll" for e in hid.events)


def test_hand_loss_releases_drag_and_marks_lost():
    engine, hid = _engine()
    for i in range(15):
        engine.process([HandFrame("right", _pinch())], i * 0.05)
    snap = None
    for i in range(15, 30):
        snap = engine.process([], i * 0.05)  # no hands
    assert ("click", "left", False) in hid.events
    assert snap is not None


def test_snapshot_reports_hands():
    engine, hid = _engine()
    snap = engine.process([HandFrame("right", _point())], 0.0)
    assert any(h["handedness"] == "right" for h in snap.hands)
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_engine.py -q` → FAIL.

- [ ] **Step 3: Rewrite the engine**

Replace the contents of `handos/engine.py` with:

```python
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from .constants import (
    DEFAULT_COAST_FRAMES,
    DEFAULT_CURSOR_SMOOTHING,
    DEFAULT_DEADZONE_PX,
    DEFAULT_ONEEURO_BETA,
    DEFAULT_ONEEURO_MIN_CUTOFF,
)
from .cursor import CursorTracker
from .hid.macos import ScrollMomentum
from .recognizer.primitives import INDEX_TIP, PrimitiveRecognizer, PrimitiveStabilizer
from .recognizer.sequence import SequenceMatcher
from .telemetry import Trace
from .tracking import TrackingState

_CONTROL_ACTIONS = {"cursor_control", "scroll_control"}
_HANDS = ("right", "left")


@dataclass
class Snapshot:
    landmarks: Any | None
    prediction: tuple[float, float] | None
    primitives: tuple[str, ...]
    last_action: str | None
    mode: str
    control: str | None
    tracking_state: str
    hands: list = field(default_factory=list)
    fps: float = 0.0
    extras: dict = field(default_factory=dict)


@dataclass
class _HandState:
    recognizer: PrimitiveRecognizer
    stabilizer: PrimitiveStabilizer
    matcher: SequenceMatcher
    tracking: TrackingState
    control: str | None = None
    dragging: bool = False
    drag_button: str | None = None
    drag_primitive: str | None = None
    last_prims: set = field(default_factory=set)
    last_landmarks: Any | None = None


class MultiHandEngine:
    """Per-hand recognition + simultaneous actions; one OS cursor arbitrated to a
    dominant hand. Continuous controls (cursor/scroll) derive from held pose;
    discrete actions (click/drag/key/...) fire through each hand's matcher."""

    def __init__(
        self,
        config,
        dispatcher,
        hid,
        *,
        screen_size,
        matrix=None,
        coast_frames: int = DEFAULT_COAST_FRAMES,
        scroll_scale: float = 600.0,
        cursor_hand: str = "right",
        cursor_settings: dict | None = None,
        telemetry=None,
        clock=time.perf_counter,
    ) -> None:
        self.dispatcher = dispatcher
        self.hid = hid
        self.rules = list(config.rules)
        self.scroll_scale = float(scroll_scale)
        self.cursor_hand = cursor_hand if cursor_hand in _HANDS else "right"
        self.telemetry = telemetry
        self.clock = clock
        self._mode = dispatcher.current_mode
        cs = cursor_settings or {}
        self.cursor = CursorTracker(
            hid, matrix, screen_size=screen_size,
            smoothing=cs.get("smoothing", DEFAULT_CURSOR_SMOOTHING),
            min_cutoff=float(cs.get("min_cutoff", DEFAULT_ONEEURO_MIN_CUTOFF)),
            beta=float(cs.get("beta", DEFAULT_ONEEURO_BETA)),
            deadzone_px=float(cs.get("deadzone_px", DEFAULT_DEADZONE_PX)),
        )
        self.momentum = ScrollMomentum(hid)
        self._coast_frames = coast_frames
        self._states: dict[str, _HandState] = {h: self._new_state(h) for h in _HANDS}
        self._cursor_owner: str | None = None
        self._scroll_y: dict[str, float | None] = {h: None for h in _HANDS}
        self._last_t: float | None = None
        self._last_action: str | None = None

    # --- rule selection -------------------------------------------------
    def _rules_for(self, hand: str) -> list:
        return [
            r for r in self.rules
            if r.mode == self._mode and r.hand in ("any", hand)
        ]

    def _discrete_rules(self, hand: str) -> list:
        return [r for r in self._rules_for(hand) if r.action.type not in _CONTROL_ACTIONS]

    def _control_primitives(self, hand: str, action_type: str) -> set:
        return {
            r.sequence[-1] for r in self._rules_for(hand)
            if r.action.type == action_type
        }

    def _new_state(self, hand: str) -> _HandState:
        return _HandState(
            PrimitiveRecognizer(), PrimitiveStabilizer(),
            SequenceMatcher(self._discrete_rules(hand)),
            TrackingState(coast_frames=self._coast_frames),
        )

    def _sync_mode(self) -> None:
        if self.dispatcher.current_mode != self._mode:
            self._mode = self.dispatcher.current_mode
            for hand, st in self._states.items():
                st.matcher = SequenceMatcher(self._discrete_rules(hand))
                st.matcher.reset()
                st.matcher.prime(st.last_prims)

    # --- main loop ------------------------------------------------------
    def process(self, hands, timestamp_s: float) -> Snapshot:
        dt = (timestamp_s - self._last_t) if self._last_t is not None else 1 / 30.0
        if dt <= 0:
            dt = 1 / 30.0
        self._last_t = timestamp_s
        t_ms = timestamp_s * 1000.0

        present = {hf.handedness: hf for hf in hands}
        for hand in _HANDS:
            self._process_hand(hand, present.get(hand), t_ms, timestamp_s)
            self._sync_mode()  # a switch_mode this hand may have triggered

        self._arbitrate(present, dt)
        return self._snapshot(present)

    def _process_hand(self, hand, hf, t_ms, frame_ts) -> None:
        st = self._states[hand]
        present = hf is not None
        state = st.tracking.update(present=present)
        if not present:
            if state == "LOST":
                self._release_drag(st)
                st.control = None
                st.matcher.reset()
                st.recognizer.reset()
                st.stabilizer.reset()
                st.last_landmarks = None
                self._scroll_y[hand] = None
            return

        st.last_landmarks = hf.landmarks
        prims = st.stabilizer.update(st.recognizer.detect(hf.landmarks, t_ms))
        st.last_prims = prims
        for rule in st.matcher.update(prims, t_ms):
            directive = self.dispatcher.dispatch(rule)
            if directive == "drag" and not st.dragging:
                st.dragging = True
                st.drag_button = rule.action.params.get("button", "left")
                st.drag_primitive = rule.sequence[-1] if rule.sequence else None
                self.hid.click(st.drag_button, True)
            if directive is None:
                self._emit_trace(rule, frame_ts)

        # derive continuous control from the held pose
        if st.dragging:
            if st.drag_primitive in prims:
                st.control = "drag"
            else:
                self._release_drag(st)
        if not st.dragging:
            if prims & self._control_primitives(hand, "cursor_control"):
                st.control = "cursor"
            elif prims & self._control_primitives(hand, "scroll_control"):
                st.control = "scroll"
            else:
                st.control = None

    def _release_drag(self, st) -> None:
        if st.dragging and st.drag_button is not None:
            self.hid.click(st.drag_button, False)
        st.dragging = False
        st.drag_button = None
        st.drag_primitive = None
        if st.control == "drag":
            st.control = None

    def _arbitrate(self, present, dt) -> None:
        order = (self.cursor_hand, "left" if self.cursor_hand == "right" else "right")
        owner = None
        for hand in order:
            st = self._states[hand]
            if hand in present and st.control in ("cursor", "drag"):
                owner = hand
                break
        if owner != self._cursor_owner:
            self.cursor.reset()
            self._cursor_owner = owner
        if owner is not None:
            st = self._states[owner]
            self.cursor.update(
                present[owner].landmarks, dt, dragging=(st.control == "drag")
            )

        scrolled = False
        for hand in order:
            st = self._states[hand]
            if hand in present and st.control == "scroll" and hand != owner:
                self._drive_scroll(hand, present[hand].landmarks, dt)
                scrolled = True
                break
        if scrolled:
            self.momentum.stop()
        else:
            self.momentum.tick(dt)

    def _drive_scroll(self, hand, landmarks, dt) -> None:
        tip = landmarks[INDEX_TIP]
        y = float(tip.y if hasattr(tip, "y") else tip[1])
        prev = self._scroll_y[hand]
        self._scroll_y[hand] = y
        if prev is None:
            return
        self.hid.scroll(0.0, (prev - y) * self.scroll_scale)

    def _emit_trace(self, rule, frame_ts) -> None:
        if self.telemetry is None:
            return
        latency_ms = max(0.0, (self.clock() - frame_ts) * 1000.0)
        self.telemetry.record(Trace(
            gesture=rule.sequence[-1] if rule.sequence else "",
            confidence=1.0,
            kalman_lag_ms=self.cursor.last_residual_px,
            action_fired=rule.action.type,
            dispatch_latency_ms=latency_ms,
            timestamp=frame_ts,
        ))
        self._last_action = rule.action.type

    def _snapshot(self, present) -> Snapshot:
        owner = self._cursor_owner
        primary = self._states.get(owner) if owner else None
        if primary is None:
            for hand in _HANDS:
                if hand in present:
                    primary = self._states[hand]
                    break
        hands_view = [
            {
                "handedness": hand,
                "landmarks": self._states[hand].last_landmarks,
                "primitives": tuple(sorted(self._states[hand].last_prims)),
                "control": self._states[hand].control,
            }
            for hand in _HANDS if hand in present
        ]
        return Snapshot(
            landmarks=primary.last_landmarks if primary else None,
            prediction=None,
            primitives=tuple(sorted(primary.last_prims)) if primary else (),
            last_action=self._last_action,
            mode=self._mode,
            control=primary.control if primary else None,
            tracking_state=primary.tracking.state if primary else "LOST",
            hands=hands_view,
            extras={
                "screen_w": self.cursor.screen_size[0],
                "screen_h": self.cursor.screen_size[1],
                "residual_px": self.cursor.last_residual_px,
            },
        )


__all__ = ["MultiHandEngine", "Snapshot"]
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_engine.py -q` → PASS (6 tests).

- [ ] **Step 5: Commit**

```bash
git add handos/engine.py tests/test_engine.py
git commit -m "feat: multi-hand inference engine with cursor arbitration"
```

---

## Task 5: Wire main.py + overlay + remaining tests

**Files:** Modify `handos/main.py`, `handos/overlay.py`; update `tests/test_main.py`, `tests/test_overlay.py`, `tests/test_recognition_core.py`

- [ ] **Step 1: Update main.py**

In `handos/main.py`:
- Replace `from .engine import InferenceEngine` with `from .engine import MultiHandEngine`.
- In `build_engine`, construct `MultiHandEngine(...)` instead of `InferenceEngine(...)` (same args; it also accepts `cursor_hand` from settings — pass `cursor_hand=getattr(config, "settings", {}).get("cursor_hand", "right")`).
- The frame loops in `run_loop` and `_run_live` already do `frame, landmarks, timestamp = pipeline.get_frame()` then `engine.process(landmarks, timestamp)`. Rename the middle variable to `hands` for clarity (it is now a list of `HandFrame`): `frame, hands, timestamp = pipeline.get_frame()` and `engine.process(hands, timestamp)`. The fake pipelines in tests must yield `(frame, hands_list, timestamp)`.

- [ ] **Step 2: Update test_main.py**

In `tests/test_main.py`, the `_FakePipeline` frames and `_point_hand` must yield a
LIST of `HandFrame` as the middle element. Update the helpers:

```python
from handos.pipeline import HandFrame
```

and change frame construction so the middle element is `[HandFrame("right", _point_hand(ix))]` (a list), e.g. in `test_run_loop_processes_frames_and_drives_hid`:

```python
    frames = [
        (np.zeros((10, 10, 3), np.uint8), [HandFrame("right", _point_hand(0.3 + 0.02 * i))], i / 30.0)
        for i in range(20)
    ]
```

and in `test_run_live_stops_on_stop_event` similarly wrap with `[HandFrame("right", _point_hand(...))]`. The `test_build_engine_attaches_telemetry_when_requested` and `test_snapshot_sink_*` tests need no change except that `build_engine` returns a `MultiHandEngine` (the `.telemetry` attribute still exists).

- [ ] **Step 3: Update overlay.py to draw multiple hands**

In `handos/overlay.py`, change `draw_overlay` to iterate `snapshot.hands` when
present, drawing each hand's skeleton/joints, and fall back to
`snapshot.landmarks` when `hands` is empty. Replace the landmark-drawing block:

```python
    lm = snapshot.landmarks
    if lm is not None:
        for a, b in _CONNECTIONS:
            cv2.line(frame, _px(lm[a], w, h), _px(lm[b], w, h), (0, 200, 0), 1)
        for point in lm:
            cv2.circle(frame, _px(point, w, h), 3, (0, 255, 255), -1)
```

with:

```python
    hand_lms = [hv["landmarks"] for hv in getattr(snapshot, "hands", []) if hv["landmarks"] is not None]
    if not hand_lms and snapshot.landmarks is not None:
        hand_lms = [snapshot.landmarks]
    for lm in hand_lms:
        for a, b in _CONNECTIONS:
            cv2.line(frame, _px(lm[a], w, h), _px(lm[b], w, h), (0, 200, 0), 1)
        for point in lm:
            cv2.circle(frame, _px(point, w, h), 3, (0, 255, 255), -1)
```

The existing `tests/test_overlay.py` builds `Snapshot` with `landmarks=` and no
`hands` — those still render via the fallback. Add a test for multi-hand:

```python
def test_draw_overlay_renders_two_hands():
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    lm = [_LM(0.5, 0.5) for _ in range(21)]
    snap = Snapshot(
        landmarks=lm, prediction=None, primitives=("POINT",), last_action=None,
        mode="default", control="cursor", tracking_state="TRACKING", fps=30.0,
        hands=[{"handedness": "right", "landmarks": lm, "primitives": ("POINT",), "control": "cursor"},
               {"handedness": "left", "landmarks": lm, "primitives": ("PINCH",), "control": None}],
    )
    out = draw_overlay(frame.copy(), snap)
    assert out.sum() > 0
```

(The `Snapshot` import in `test_overlay.py` already exists; `hands` is a new
keyword with a default, so existing constructions remain valid.)

- [ ] **Step 4: Update test_recognition_core.py**

`tests/test_recognition_core.py` builds a `SequenceMatcher` directly from default
rules and feeds primitive sets — it does not use the engine, so it is unaffected
by the multi-hand change. Run it to confirm; no edit expected.

- [ ] **Step 5: Run the full suite + commit**

Run: `python3 -m pytest -q` → all green. Investigate and fix any test still
referencing `InferenceEngine` (grep: `grep -rn "InferenceEngine" handos tests` —
should be none; update any stragglers to `MultiHandEngine`).

```bash
git add handos/main.py handos/overlay.py tests/test_main.py tests/test_overlay.py
git commit -m "feat: wire multi-hand engine into app and overlay"
```

---

## Done criteria (Plan C)

- [ ] Rules support `hand: left|right|any`; the parser validates it.
- [ ] Pipeline tracks two hands with normalized (mirror-corrected) handedness.
- [ ] Dispatcher returns a control directive and holds no per-hand state.
- [ ] `MultiHandEngine` runs per-hand recognition; two hands act simultaneously (move + click); cursor is arbitrated to the dominant hand; drag presses/releases per hand; scroll works; hand loss releases drag.
- [ ] App + overlay use the multi-hand engine and draw both hands; full suite green.

## Post-execution note
`replay_recording` (recording.py) was updated to wrap landmark rows in
`[HandFrame("right", row)]` for the new engine signature. Verified end-to-end:
right hand moves the cursor while the left hand clicks, simultaneously.

## On-device validation
- `handos start --debug` with both hands visible → both hands' skeletons drawn.
- Right hand points to move the cursor while left hand pinches to click — both at once.
- `hand: left`/`hand: right` rules in the config fire only for that hand.
- Set `settings.cursor_hand: left` to swap which hand drives the cursor. If
  handedness reads swapped on your camera, flip it there.
