# HandOS Recognition Core Implementation Plan (Phase 1, Plan 2 of 3)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn a stream of hand landmarks into dispatched actions: geometry primitives (spec-exact formulas) → greedy-with-timeout sequence matching → a Lark-parsed gesture DSL with per-app `when:` gating and modes → an action dispatcher driving the HID.

**Architecture:** `recognizer/primitives.py` classifies each frame's landmarks into a set of primitives (10 pose classes + directional swipes) using the spec's wrist-distance finger formulas. `recognizer/sequence.py` is an edge-driven `SequenceMatcher` that fires a rule only when its primitive sequence completes with gaps within tolerance and the terminal hold satisfies its timing window — deferring single-primitive rules until a gap timeout so a longer rule can win. `dsl/` defines a Lark grammar for gesture match-expressions, a parser that builds `GestureRule` ASTs from the YAML document, and an `ActionDispatcher`/`ModeManager` that applies `when:`/mode gating and drives the HID. The HID gains keyboard support (`key_combo`).

**Tech Stack:** Python 3.12, NumPy, Lark 1.3, PyYAML, PyObjC AppKit (`NSWorkspace`, injectable for tests), the Plan 1 `AbstractHID`/`MacOSHID`.

**Reference spec:** `docs/superpowers/specs/2026-06-03-handos-realtime-core-design.md`

**Validated before authoring:** the `SequenceMatcher` logic (all 5 spec timing cases), the Lark grammar/parser (every config expression), and the primitive classification (10 classes) were prototyped and verified. The code below is the verified code.

**Reuse note:** The existing `handos/runtime.py` (`PrimitiveDetector`, `_ConfigParser`, `GestureRuntime`) is the OLD recognition stack (y-comparison fingers, hand-written YAML parser). It is REPLACED by `recognizer/` + `dsl/`. `runtime.py` is deleted in Plan 3 cleanup (it is still imported by the legacy `cli.py`/tests until then). Do not edit `runtime.py` in this plan.

---

## File structure (this plan)

- Modify: `handos/constants.py` — recognition defaults
- Modify: `pyproject.toml` — add `lark>=1.1`, `pyobjc-framework-Cocoa` (darwin)
- Create: `handos/recognizer/__init__.py`, `handos/recognizer/primitives.py`, `handos/recognizer/sequence.py`
- Create: `handos/dsl/__init__.py`, `handos/dsl/grammar.lark`, `handos/dsl/nodes.py`, `handos/dsl/parser.py`, `handos/dsl/dispatcher.py`
- Modify: `handos/hid/base.py`, `handos/hid/macos.py` — add `key_combo`
- Create: `config/default_gestures.yaml`
- Tests: `tests/test_primitives.py`, `tests/test_sequence.py`, `tests/test_dsl.py`, `tests/test_dispatcher.py`, `tests/test_recognition_core.py`

Run only this plan's test files plus Plan 1's as the gate (legacy `tests/test_cursor_calibration_cli.py` and `tests/test_runtime.py` are cleaned in Plan 3).

---

## Task 1: Constants and package scaffolding

**Files:** Modify `handos/constants.py`, `pyproject.toml`; create `handos/recognizer/__init__.py`, `handos/dsl/__init__.py`

- [ ] **Step 1: Add constants**

Append to `handos/constants.py` (before `default_handos_dir`) and add each name to `__all__`:

```python
# Recognition core (Plan 2)
DEFAULT_PINCH_THRESHOLD = 0.05          # raw normalized thumb-index tip distance
DEFAULT_FINGER_EXTEND_RATIO = 1.1       # tip_dist > pip_dist * ratio
DEFAULT_THUMB_EXTEND_RATIO = 1.2
DEFAULT_SWIPE_VELOCITY = 1.8            # normalized wrist units / sec
DEFAULT_SWIPE_MIN_TRAVEL = 0.12         # normalized units within the window
DEFAULT_SEQUENCE_GAP_MS = 400.0
DEFAULT_RECOGNITION_MODE = "default"
```

- [ ] **Step 2: Add dependencies**

In `pyproject.toml`, add to `dependencies`: `"lark>=1.1"` and
`"pyobjc-framework-Cocoa>=9.0; sys_platform == 'darwin'"`. Then run
`python -m pip install -e ".[dev]"` (lark is already importable in this env;
this records it). Verify: `python3 -c "import lark; print(lark.__version__)"`.

- [ ] **Step 3: Create empty packages**

Create `handos/recognizer/__init__.py`:
```python
```
(empty file)

Create `handos/dsl/__init__.py`:
```python
```
(empty file)

- [ ] **Step 4: Verify + commit**

Run: `python3 -c "import handos.recognizer, handos.dsl, handos.constants as c; print(c.DEFAULT_PINCH_THRESHOLD)"` → `0.05`

```bash
git add handos/constants.py pyproject.toml handos/recognizer/__init__.py handos/dsl/__init__.py
git commit -m "feat: scaffold recognition-core packages and constants"
```

---

## Task 2: Primitive geometry helpers (spec-exact formulas)

**Files:** Create `handos/recognizer/primitives.py`; Test `tests/test_primitives.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_primitives.py`:

```python
from __future__ import annotations

import numpy as np
import pytest

from handos.recognizer.primitives import (
    finger_extended,
    pinch_distance,
    thumb_extended,
)

WRIST = 0


def _base_hand():
    # 21 points; wrist at bottom-center, MCPs in a row above it.
    lm = np.tile(np.array([0.5, 0.95]), (21, 1)).astype(float)
    lm[2] = [0.42, 0.85]   # THUMB_MCP
    lm[3] = [0.40, 0.82]   # THUMB_IP
    lm[5] = [0.50, 0.70]   # INDEX_MCP
    lm[9] = [0.55, 0.70]   # MIDDLE_MCP
    lm[13] = [0.60, 0.71]  # RING_MCP
    lm[17] = [0.65, 0.73]  # PINKY_MCP
    return lm


def _extend(lm, tip, pip, mcp):
    lm[pip] = lm[mcp] + [0.0, -0.12]
    lm[tip] = lm[mcp] + [0.0, -0.28]


def _curl(lm, tip, pip, mcp):
    lm[pip] = lm[mcp] + [0.0, -0.10]
    lm[tip] = lm[mcp] + [0.0, 0.06]


def test_finger_extended_true_when_tip_far_from_wrist():
    lm = _base_hand()
    _extend(lm, 8, 6, 5)
    assert finger_extended(lm, 8, 6, 5) is True


def test_finger_extended_false_when_curled():
    lm = _base_hand()
    _curl(lm, 8, 6, 5)
    assert finger_extended(lm, 8, 6, 5) is False


def test_thumb_extended_true_when_tip_far_from_mcp():
    lm = _base_hand()
    lm[4] = [0.30, 0.78]
    assert thumb_extended(lm) is True


def test_pinch_distance_measures_thumb_to_index():
    lm = _base_hand()
    lm[4] = [0.50, 0.50]
    lm[8] = [0.53, 0.54]
    assert pinch_distance(lm) == pytest.approx(0.05, abs=1e-9)
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_primitives.py -q` → FAIL (ImportError).

- [ ] **Step 3: Write minimal implementation**

Create `handos/recognizer/primitives.py`:

```python
from __future__ import annotations

import numpy as np

from ..constants import (
    DEFAULT_FINGER_EXTEND_RATIO,
    DEFAULT_PINCH_THRESHOLD,
    DEFAULT_THUMB_EXTEND_RATIO,
)

# MediaPipe hand landmark indices.
WRIST = 0
THUMB_IP = 3
THUMB_TIP = 4
THUMB_MCP = 2
INDEX_TIP = 8
INDEX_PIP = 6
INDEX_MCP = 5
MIDDLE_TIP = 12
MIDDLE_PIP = 10
MIDDLE_MCP = 9
RING_TIP = 16
RING_PIP = 14
RING_MCP = 13
PINKY_TIP = 20
PINKY_PIP = 18
PINKY_MCP = 17


def _xy(landmarks, idx) -> np.ndarray:
    p = landmarks[idx]
    if hasattr(p, "x"):
        return np.array([float(p.x), float(p.y)])
    return np.array([float(p[0]), float(p[1])])


def finger_extended(landmarks, tip_idx, pip_idx, mcp_idx) -> bool:
    wrist = _xy(landmarks, WRIST)
    tip_dist = np.linalg.norm(_xy(landmarks, tip_idx) - wrist)
    pip_dist = np.linalg.norm(_xy(landmarks, pip_idx) - wrist)
    return bool(tip_dist > pip_dist * DEFAULT_FINGER_EXTEND_RATIO)


def thumb_extended(landmarks) -> bool:
    mcp = _xy(landmarks, THUMB_MCP)
    tip_dist = np.linalg.norm(_xy(landmarks, THUMB_TIP) - mcp)
    ip_dist = np.linalg.norm(_xy(landmarks, THUMB_IP) - mcp)
    return bool(tip_dist > ip_dist * DEFAULT_THUMB_EXTEND_RATIO)


def pinch_distance(landmarks) -> float:
    return float(np.linalg.norm(_xy(landmarks, THUMB_TIP) - _xy(landmarks, INDEX_TIP)))
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_primitives.py -q` → PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add handos/recognizer/primitives.py tests/test_primitives.py
git commit -m "feat: add spec-exact finger geometry helpers"
```

---

## Task 3: PrimitiveRecognizer — pose classification (10 classes + UNKNOWN)

**Files:** Modify `handos/recognizer/primitives.py`; Test `tests/test_primitives.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_primitives.py`:

```python
from handos.recognizer.primitives import PrimitiveRecognizer


def _hand(*, idx=False, mid=False, rng=False, pky=False, thb=False, pinch=False):
    lm = _base_hand()
    for ext, (t, p, m) in zip(
        (idx, mid, rng, pky),
        ((8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)),
    ):
        (_extend if ext else _curl)(lm, t, p, m)
    lm[4] = [0.30, 0.78] if thb else [0.46, 0.84]
    if pinch:
        lm[4] = lm[8] + [0.01, 0.01]
    return lm


def _classify(lm):
    return PrimitiveRecognizer().detect(lm, timestamp_ms=0.0)


def test_point():
    assert "POINT" in _classify(_hand(idx=True))
    assert "L_SHAPE" not in _classify(_hand(idx=True))


def test_two_finger():
    assert "TWO_FINGER" in _classify(_hand(idx=True, mid=True))


def test_open_palm():
    assert "OPEN_PALM" in _classify(_hand(idx=True, mid=True, rng=True, pky=True, thb=True))


def test_fist():
    assert "FIST" in _classify(_hand())


def test_l_shape_excludes_pinch():
    prims = _classify(_hand(idx=True, thb=True))
    assert "L_SHAPE" in prims
    assert "PINCH" not in prims


def test_thumbs_up():
    assert "THUMBS_UP" in _classify(_hand(thb=True))


def test_pinch_not_lshape():
    prims = _classify(_hand(idx=True, pinch=True))
    assert "PINCH" in prims
    assert "L_SHAPE" not in prims


def test_ambiguous_is_unknown():
    # index + pinky only (a "rock" sign) maps to no defined class.
    assert _classify(_hand(idx=True, pky=True)) == {"UNKNOWN"}
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_primitives.py -q` → FAIL (no `PrimitiveRecognizer`).

- [ ] **Step 3: Write minimal implementation**

Append to `handos/recognizer/primitives.py`:

```python
POSE_PRIMITIVES = (
    "POINT",
    "TWO_FINGER",
    "OPEN_PALM",
    "FIST",
    "L_SHAPE",
    "THUMBS_UP",
    "PINCH",
)
SWIPE_PRIMITIVES = ("SWIPE_LEFT", "SWIPE_RIGHT", "SWIPE_UP", "SWIPE_DOWN")
ALL_PRIMITIVES = POSE_PRIMITIVES + SWIPE_PRIMITIVES


class PrimitiveRecognizer:
    """Classifies a single frame of landmarks into a set of primitives."""

    def __init__(self, *, pinch_threshold: float = DEFAULT_PINCH_THRESHOLD) -> None:
        self.pinch_threshold = float(pinch_threshold)

    def detect(self, landmarks, timestamp_ms: float) -> set[str]:
        idx = finger_extended(landmarks, INDEX_TIP, INDEX_PIP, INDEX_MCP)
        mid = finger_extended(landmarks, MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP)
        rng = finger_extended(landmarks, RING_TIP, RING_PIP, RING_MCP)
        pky = finger_extended(landmarks, PINKY_TIP, PINKY_PIP, PINKY_MCP)
        thb = thumb_extended(landmarks)
        pinched = pinch_distance(landmarks) < self.pinch_threshold

        prims: set[str] = set()
        if pinched:
            prims.add("PINCH")
        if idx and not mid and not rng and not pky and not thb:
            prims.add("POINT")
        if idx and mid and not rng and not pky:
            prims.add("TWO_FINGER")
        if idx and mid and rng and pky and thb:
            prims.add("OPEN_PALM")
        if not idx and not mid and not rng and not pky and not thb:
            prims.add("FIST")
        # L_SHAPE is thumb+index spread apart; a pinch (tips together) is not L.
        if idx and thb and not mid and not rng and not pky and not pinched:
            prims.add("L_SHAPE")
        if thb and not idx and not mid and not rng and not pky:
            prims.add("THUMBS_UP")

        if not prims:
            prims.add("UNKNOWN")
        return prims
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_primitives.py -q` → PASS (12 tests).

- [ ] **Step 5: Commit**

```bash
git add handos/recognizer/primitives.py tests/test_primitives.py
git commit -m "feat: add primitive pose recognizer for ten classes"
```

---

## Task 4: Swipe detection (wrist velocity)

**Files:** Modify `handos/recognizer/primitives.py`; Test `tests/test_primitives.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_primitives.py`:

```python
def _flat_hand_at(wx, wy):
    lm = _base_hand()
    lm[WRIST] = [wx, wy]
    return lm


def test_fast_rightward_motion_emits_swipe_right():
    r = PrimitiveRecognizer()
    r.detect(_flat_hand_at(0.2, 0.5), timestamp_ms=0.0)
    prims = r.detect(_flat_hand_at(0.55, 0.5), timestamp_ms=50.0)  # 0.35 in 50ms = 7/s
    assert "SWIPE_RIGHT" in prims


def test_slow_motion_does_not_swipe():
    r = PrimitiveRecognizer()
    r.detect(_flat_hand_at(0.20, 0.5), timestamp_ms=0.0)
    prims = r.detect(_flat_hand_at(0.205, 0.5), timestamp_ms=50.0)
    assert not any(p.startswith("SWIPE") for p in prims)
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_primitives.py -k swipe -q` → FAIL.

- [ ] **Step 3: Write minimal implementation**

In `handos/recognizer/primitives.py`, add the swipe imports at the top:

```python
from ..constants import (
    DEFAULT_FINGER_EXTEND_RATIO,
    DEFAULT_PINCH_THRESHOLD,
    DEFAULT_SWIPE_MIN_TRAVEL,
    DEFAULT_SWIPE_VELOCITY,
    DEFAULT_THUMB_EXTEND_RATIO,
)
```

Change `PrimitiveRecognizer.__init__` to also accept swipe settings and store
previous-wrist state, and append swipe detection to `detect`:

```python
    def __init__(
        self,
        *,
        pinch_threshold: float = DEFAULT_PINCH_THRESHOLD,
        swipe_velocity: float = DEFAULT_SWIPE_VELOCITY,
        swipe_min_travel: float = DEFAULT_SWIPE_MIN_TRAVEL,
    ) -> None:
        self.pinch_threshold = float(pinch_threshold)
        self.swipe_velocity = float(swipe_velocity)
        self.swipe_min_travel = float(swipe_min_travel)
        self._prev_wrist: tuple[float, float, float] | None = None

    def reset(self) -> None:
        self._prev_wrist = None
```

In `detect`, replace the final `if not prims:` block with swipe handling first:

```python
        prims |= self._detect_swipe(landmarks, timestamp_ms)

        if not prims:
            prims.add("UNKNOWN")
        return prims

    def _detect_swipe(self, landmarks, timestamp_ms: float) -> set[str]:
        wrist = _xy(landmarks, WRIST)
        prev = self._prev_wrist
        self._prev_wrist = (float(wrist[0]), float(wrist[1]), float(timestamp_ms))
        if prev is None:
            return set()
        dt_s = (timestamp_ms - prev[2]) / 1000.0
        if dt_s <= 0:
            return set()
        dx = wrist[0] - prev[0]
        dy = wrist[1] - prev[1]
        out: set[str] = set()
        if abs(dx) >= self.swipe_min_travel and abs(dx) >= abs(dy):
            if abs(dx) / dt_s >= self.swipe_velocity:
                out.add("SWIPE_RIGHT" if dx > 0 else "SWIPE_LEFT")
        if abs(dy) >= self.swipe_min_travel and abs(dy) > abs(dx):
            if abs(dy) / dt_s >= self.swipe_velocity:
                out.add("SWIPE_DOWN" if dy > 0 else "SWIPE_UP")
        return out
```

(Note: a moving flat hand may also classify as UNKNOWN-suppressed once a swipe
is present; that is fine — swipes coexist with pose primitives.)

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_primitives.py -q` → PASS (14 tests).

- [ ] **Step 5: Commit**

```bash
git add handos/recognizer/primitives.py tests/test_primitives.py
git commit -m "feat: add wrist-velocity swipe detection"
```

---

## Task 5: DSL AST nodes, Lark grammar, and expression parser

**Files:** Create `handos/dsl/nodes.py`, `handos/dsl/grammar.lark`, `handos/dsl/parser.py`; Test `tests/test_dsl.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_dsl.py`:

```python
from __future__ import annotations

import math

import pytest

from handos.dsl.parser import GestureSyntaxError, parse_match_expression


def test_single_primitive():
    m = parse_match_expression("POINT")
    assert m.sequence == ("POINT",)
    assert m.min_hold_ms == 0.0
    assert m.max_hold_ms == math.inf


def test_hold_window():
    m = parse_match_expression("PINCH hold 0..300ms")
    assert m.sequence == ("PINCH",)
    assert m.min_hold_ms == 0.0
    assert m.max_hold_ms == 300.0


def test_hold_minimum():
    m = parse_match_expression("PINCH hold 300ms")
    assert m.min_hold_ms == 300.0
    assert m.max_hold_ms == math.inf


def test_sequence_with_gap():
    m = parse_match_expression("FIST > SWIPE_RIGHT gap 400ms")
    assert m.sequence == ("FIST", "SWIPE_RIGHT")
    assert m.max_sequence_gap_ms == 400.0


def test_bad_expression_raises():
    with pytest.raises(GestureSyntaxError):
        parse_match_expression("PINCH foo")
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_dsl.py -q` → FAIL.

- [ ] **Step 3: Write the implementation**

Create `handos/dsl/nodes.py`:

```python
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TimingConstraints:
    min_hold_ms: float = 0.0
    max_hold_ms: float = math.inf
    max_sequence_gap_ms: float = 400.0


@dataclass(frozen=True)
class Match:
    sequence: tuple[str, ...]
    min_hold_ms: float = 0.0
    max_hold_ms: float = math.inf
    max_sequence_gap_ms: float = 400.0

    @property
    def timing(self) -> TimingConstraints:
        return TimingConstraints(
            self.min_hold_ms, self.max_hold_ms, self.max_sequence_gap_ms
        )


@dataclass(frozen=True)
class WhenClause:
    active_app: str | None = None


@dataclass(frozen=True)
class Action:
    type: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GestureRule:
    name: str
    mode: str
    sequence: tuple[str, ...]
    timing: TimingConstraints
    action: Action
    when: WhenClause | None = None
```

Create `handos/dsl/grammar.lark`:

```
start: sequence gapclause?
sequence: step (">" step)*
step: PRIMITIVE holdclause?
holdclause: "hold" range
range: NUMBER ".." NUMBER "ms"   -> window
     | NUMBER "ms"               -> minimum
gapclause: "gap" NUMBER "ms"
PRIMITIVE: /[A-Z][A-Z_]*/
NUMBER: /\d+/
%import common.WS
%ignore WS
```

Create `handos/dsl/parser.py`:

```python
from __future__ import annotations

import math
from pathlib import Path

from lark import Lark, Transformer
from lark.exceptions import LarkError

from .nodes import Match

_GRAMMAR_PATH = Path(__file__).with_name("grammar.lark")


class GestureSyntaxError(ValueError):
    """Raised when a gesture match-expression cannot be parsed."""


class _MatchTransformer(Transformer):
    def NUMBER(self, token):
        return float(token)

    def PRIMITIVE(self, token):
        return str(token)

    def window(self, children):
        return ("window", children[0], children[1])

    def minimum(self, children):
        return ("minimum", children[0])

    def holdclause(self, children):
        return children[0]

    def step(self, children):
        primitive = children[0]
        hold = children[1] if len(children) > 1 else None
        return (primitive, hold)

    def sequence(self, children):
        return list(children)

    def gapclause(self, children):
        return float(children[0])

    def start(self, children):
        steps = children[0]
        gap = children[1] if len(children) > 1 else 400.0
        sequence = tuple(step[0] for step in steps)
        min_hold, max_hold = 0.0, math.inf
        terminal_hold = steps[-1][1]
        if terminal_hold is not None:
            if terminal_hold[0] == "window":
                min_hold, max_hold = terminal_hold[1], terminal_hold[2]
            else:
                min_hold = terminal_hold[1]
        return Match(
            sequence=sequence,
            min_hold_ms=min_hold,
            max_hold_ms=max_hold,
            max_sequence_gap_ms=gap,
        )


_parser = Lark(
    _GRAMMAR_PATH.read_text(encoding="utf-8"),
    parser="lalr",
    transformer=_MatchTransformer(),
)


def parse_match_expression(expression: str) -> Match:
    try:
        return _parser.parse(expression)
    except LarkError as exc:
        raise GestureSyntaxError(f"invalid gesture expression: {expression!r}") from exc
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_dsl.py -q` → PASS (5 tests).

- [ ] **Step 5: Commit**

```bash
git add handos/dsl/nodes.py handos/dsl/grammar.lark handos/dsl/parser.py tests/test_dsl.py
git commit -m "feat: add lark gesture-expression grammar and parser"
```

---

## Task 6: GestureConfigParser — YAML document to GestureRule list

**Files:** Modify `handos/dsl/parser.py`; Test `tests/test_dsl.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_dsl.py`:

```python
from handos.dsl.parser import parse_config
from handos.dsl.nodes import GestureRule

_CONFIG = {
    "settings": {"default_mode": "default"},
    "modes": {
        "default": [
            {"match": "POINT", "action": {"type": "cursor_control"}},
            {"match": "PINCH hold 0..300ms", "action": {"type": "click", "button": "left"}},
            {
                "match": "OPEN_PALM hold 400ms",
                "when": {"active_app": "us.zoom.xos"},
                "action": {"type": "key_combo", "keys": ["cmd", "shift", "a"]},
            },
            {"match": "L_SHAPE hold 500ms", "action": {"type": "switch_mode", "target": "scroll"}},
        ],
        "scroll": [
            {"match": "POINT", "action": {"type": "scroll_control"}},
        ],
    },
}


def test_parse_config_builds_rules():
    cfg = parse_config(_CONFIG)
    assert cfg.default_mode == "default"
    assert len(cfg.rules) == 5
    assert all(isinstance(r, GestureRule) for r in cfg.rules)


def test_parse_config_when_clause():
    cfg = parse_config(_CONFIG)
    zoom = [r for r in cfg.rules if r.when and r.when.active_app == "us.zoom.xos"]
    assert len(zoom) == 1
    assert zoom[0].action.type == "key_combo"
    assert zoom[0].action.params["keys"] == ["cmd", "shift", "a"]


def test_parse_config_modes_assigned():
    cfg = parse_config(_CONFIG)
    scroll_rules = [r for r in cfg.rules if r.mode == "scroll"]
    assert len(scroll_rules) == 1
    assert scroll_rules[0].action.type == "scroll_control"


def test_parse_config_rejects_unknown_action():
    bad = {"modes": {"default": [{"match": "POINT", "action": {"type": "nope"}}]}}
    with pytest.raises(GestureSyntaxError):
        parse_config(bad)


def test_parse_config_rejects_switch_to_unknown_mode():
    bad = {
        "modes": {"default": [
            {"match": "POINT", "action": {"type": "switch_mode", "target": "ghost"}},
        ]},
    }
    with pytest.raises(GestureSyntaxError):
        parse_config(bad)
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_dsl.py -q` → FAIL.

- [ ] **Step 3: Write the implementation**

Append to `handos/dsl/parser.py` (add `from dataclasses import dataclass` and
`from .nodes import Action, GestureRule, WhenClause` to the imports):

```python
KNOWN_ACTIONS = frozenset(
    {"cursor_control", "scroll_control", "click", "drag_start",
     "key_combo", "shell", "switch_mode"}
)


@dataclass(frozen=True)
class ParsedConfig:
    default_mode: str
    modes: tuple[str, ...]
    rules: tuple[GestureRule, ...]


def parse_config(document) -> ParsedConfig:
    if not isinstance(document, dict):
        raise GestureSyntaxError("config root must be a mapping")
    modes_doc = document.get("modes")
    if not isinstance(modes_doc, dict) or not modes_doc:
        raise GestureSyntaxError("config must define a non-empty 'modes' mapping")
    mode_names = tuple(modes_doc.keys())
    settings = document.get("settings") or {}
    default_mode = settings.get("default_mode", mode_names[0])
    if default_mode not in mode_names:
        raise GestureSyntaxError(f"unknown default_mode: {default_mode}")

    rules: list[GestureRule] = []
    for mode, raw_rules in modes_doc.items():
        if not isinstance(raw_rules, list):
            raise GestureSyntaxError(f"mode {mode!r} must be a list of rules")
        for index, raw in enumerate(raw_rules):
            rules.append(_build_rule(raw, mode, index, mode_names))
    return ParsedConfig(default_mode, mode_names, tuple(rules))


def _build_rule(raw, mode, index, mode_names) -> GestureRule:
    if not isinstance(raw, dict) or "match" not in raw or "action" not in raw:
        raise GestureSyntaxError(f"{mode}[{index}] needs 'match' and 'action'")
    match = parse_match_expression(str(raw["match"]))
    action = _build_action(raw["action"], mode, index, mode_names)
    when = None
    if "when" in raw:
        active_app = (raw["when"] or {}).get("active_app")
        when = WhenClause(active_app=active_app)
    name = raw.get("name", f"{mode}[{index}]:{raw['match']}")
    return GestureRule(
        name=name,
        mode=mode,
        sequence=match.sequence,
        timing=match.timing,
        action=action,
        when=when,
    )


def _build_action(raw, mode, index, mode_names) -> Action:
    if not isinstance(raw, dict) or "type" not in raw:
        raise GestureSyntaxError(f"{mode}[{index}].action needs a 'type'")
    atype = str(raw["type"])
    if atype not in KNOWN_ACTIONS:
        raise GestureSyntaxError(f"unknown action type: {atype}")
    params = {k: v for k, v in raw.items() if k != "type"}
    if atype == "switch_mode":
        target = params.get("target")
        if target not in mode_names:
            raise GestureSyntaxError(f"switch_mode target not a known mode: {target}")
    if atype == "key_combo" and not params.get("keys"):
        raise GestureSyntaxError(f"{mode}[{index}] key_combo needs 'keys'")
    return Action(type=atype, params=params)
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_dsl.py -q` → PASS (10 tests).

- [ ] **Step 5: Commit**

```bash
git add handos/dsl/parser.py tests/test_dsl.py
git commit -m "feat: parse gesture config document into rule asts"
```

---

## Task 7: SequenceMatcher — greedy-with-timeout (VERIFIED logic)

**Files:** Create `handos/recognizer/sequence.py`; Test `tests/test_sequence.py`

This matcher's logic was prototyped against all 5 spec cases and verified. Use
the code exactly.

- [ ] **Step 1: Write the failing test (the 5 spec cases)**

Create `tests/test_sequence.py`:

```python
from __future__ import annotations

import math

from handos.dsl.nodes import GestureRule, TimingConstraints, Action
from handos.recognizer.sequence import SequenceMatcher

INF = math.inf


def _rule(name, seq, min_hold=0.0, max_hold=INF, gap=400.0):
    return GestureRule(
        name=name, mode="default", sequence=tuple(seq),
        timing=TimingConstraints(min_hold, max_hold, gap),
        action=Action("click"),
    )


def _run(rules, frames):
    m = SequenceMatcher(rules)
    fired = []
    for prims, t in frames:
        fired += [(r.name, t) for r in m.update(set(prims), t)]
    return fired


def test_pinch_within_max_hold_matches():
    a = _rule("click", ["PINCH"], min_hold=0.0, max_hold=300.0)
    fired = _run([a], [(set(), 0), ({"PINCH"}, 10), ({"PINCH"}, 210), (set(), 215)])
    assert ("click", 215) in fired


def test_pinch_exceeding_max_hold_does_not_match():
    a = _rule("click", ["PINCH"], min_hold=0.0, max_hold=300.0)
    fired = _run([a], [(set(), 0), ({"PINCH"}, 10), ({"PINCH"}, 410), (set(), 415)])
    assert fired == []


def test_sequence_within_gap_matches():
    c = _rule("ctrlright", ["FIST", "SWIPE_RIGHT"], gap=400.0)
    fired = _run([c], [(set(), 0), ({"FIST"}, 10), (set(), 60),
                       ({"SWIPE_RIGHT"}, 310), (set(), 360)])
    assert any(name == "ctrlright" for name, _ in fired)


def test_sequence_exceeding_gap_does_not_match():
    c = _rule("ctrlright", ["FIST", "SWIPE_RIGHT"], gap=400.0)
    fired = _run([c], [(set(), 0), ({"FIST"}, 10), (set(), 60),
                       ({"SWIPE_RIGHT"}, 610), (set(), 660)])
    assert fired == []


def test_greedy_single_primitive_waits_for_gap_when_extendable():
    a = _rule("pinch_only", ["PINCH"], min_hold=0.0, max_hold=INF, gap=400.0)
    b = _rule("pinch_swipe", ["PINCH", "SWIPE_RIGHT"], gap=400.0)
    m = SequenceMatcher([a, b])
    # Through t=310 (within gap of rise@10), pinch_only must NOT fire.
    for prims, t in [(set(), 0), ({"PINCH"}, 10), ({"PINCH"}, 210), ({"PINCH"}, 310)]:
        assert m.update(set(prims), t) == []
    # After the gap elapses, pinch_only fires.
    fired = m.update({"PINCH"}, 460)
    assert [r.name for r in fired] == ["pinch_only"]
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_sequence.py -q` → FAIL.

- [ ] **Step 3: Write the implementation**

Create `handos/recognizer/sequence.py`:

```python
from __future__ import annotations

import math
from dataclasses import dataclass

INF = math.inf
_EDGE_HORIZON_MS = 5000.0


@dataclass
class _Edge:
    primitive: str
    rise: float
    fall: float | None = None


class SequenceMatcher:
    """Edge-driven greedy-with-timeout matcher.

    A rule fires when its primitive sequence appears in order with inter-step
    gaps <= max_sequence_gap_ms AND the terminal primitive's hold satisfies its
    timing window. Timing semantics for the terminal primitive:
      * bounded max_hold (tap): fires on RELEASE if hold in [min, max]
      * min>0, max=inf (hold): fires WHILE held once duration >= min
      * min=0, max=inf (instant): fires once it cannot be extended into a
        longer rule sharing this prefix and the gap window has elapsed.
    """

    def __init__(self, rules) -> None:
        self.rules = list(rules)
        self._prev: set[str] = set()
        self._edges: list[_Edge] = []
        self._fired: set[str] = set()
        self._max_gap = max(
            (r.timing.max_sequence_gap_ms for r in self.rules), default=400.0
        )

    def reset(self) -> None:
        self._prev = set()
        self._edges = []
        self._fired = set()

    def update(self, primitives: set[str], t: float) -> list:
        primitives = set(primitives)
        for p in sorted(primitives - self._prev):
            self._edges.append(_Edge(p, t))
        for p in sorted(self._prev - primitives):
            for edge in reversed(self._edges):
                if edge.primitive == p and edge.fall is None:
                    edge.fall = t
                    break
        self._prev = primitives

        horizon = t - (self._max_gap + _EDGE_HORIZON_MS)
        self._edges = [e for e in self._edges if (e.fall or e.rise) >= horizon]
        # Forget fired-episode keys whose terminal edge has aged out, so the
        # same primitive can fire again on a fresh press.
        active_rises = {f"{e.rise}" for e in self._edges}
        self._fired = {k for k in self._fired if k.split("@", 1)[1] in active_rises}

        fired = []
        for rule in self.rules:
            if self._ready(rule, primitives, t):
                fired.append(rule)
        return fired

    def _align(self, rule, t):
        seq = rule.sequence
        gap = rule.timing.max_sequence_gap_ms
        idx = len(seq) - 1
        chosen = [None] * len(seq)
        last_rise = None
        for edge in reversed(self._edges):
            if idx < 0:
                break
            if edge.primitive == seq[idx]:
                if last_rise is not None and (last_rise - edge.rise) > gap:
                    return None
                chosen[idx] = edge
                last_rise = edge.rise
                idx -= 1
        return None if idx >= 0 else chosen

    def _ready(self, rule, primitives, t) -> bool:
        chosen = self._align(rule, t)
        if chosen is None:
            return False
        terminal = chosen[-1]
        tc = rule.timing
        key = f"{rule.name}@{terminal.rise}"
        if key in self._fired:
            return False

        if rule.sequence[-1] in primitives:
            held = t - terminal.rise
            if tc.max_hold_ms == INF and tc.min_hold_ms > 0:
                if held >= tc.min_hold_ms:
                    return self._commit(key)
                return False
            if tc.max_hold_ms != INF:
                return False  # bounded tap: wait for release
            if self._could_extend(rule, terminal, t):
                return False
            if (t - terminal.rise) < tc.max_sequence_gap_ms and self._has_longer_prefix(rule):
                return False
            return self._commit(key)

        held = (terminal.fall or t) - terminal.rise
        if tc.min_hold_ms <= held <= tc.max_hold_ms:
            return self._commit(key)
        return False

    def _has_longer_prefix(self, rule) -> bool:
        n = len(rule.sequence)
        return any(
            other is not rule
            and len(other.sequence) > n
            and other.sequence[:n] == rule.sequence
            for other in self.rules
        )

    def _could_extend(self, rule, terminal, t) -> bool:
        n = len(rule.sequence)
        for other in self.rules:
            if other is rule:
                continue
            if len(other.sequence) > n and other.sequence[:n] == rule.sequence:
                if (t - terminal.rise) <= other.timing.max_sequence_gap_ms:
                    return True
        return False

    def _commit(self, key) -> bool:
        self._fired.add(key)
        return True
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_sequence.py -q` → PASS (5 tests).

- [ ] **Step 5: Commit**

```bash
git add handos/recognizer/sequence.py tests/test_sequence.py
git commit -m "feat: add greedy-with-timeout sequence matcher"
```

---

## Task 8: HID keyboard support (key_combo)

**Files:** Modify `handos/hid/base.py`, `handos/hid/macos.py`; Test `tests/test_hid.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_hid.py`:

```python
def test_macos_hid_dry_run_records_key_combo():
    hid = MacOSHID(dry_run=True)
    hid.key_combo(["cmd", "shift", "a"])
    assert ("key_combo", ("cmd", "shift", "a")) in hid.events


def test_macos_hid_key_combo_rejects_unknown_key():
    hid = MacOSHID(dry_run=True)
    with pytest.raises(ValueError):
        hid.key_combo(["cmd", "florble"])
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_hid.py -k key_combo -q` → FAIL.

- [ ] **Step 3: Write the implementation**

In `handos/hid/base.py`, add an abstract method to `AbstractHID`:

```python
    @abstractmethod
    def key_combo(self, keys) -> None:
        """Press a chord of keys (modifiers + one key) then release them."""
```

In `handos/hid/macos.py`, add a key-code table and method. Add near the top
(after `_MOUSE_BUTTONS`):

```python
# Carbon/HIToolbox virtual key codes for the keys the default config uses.
_MODIFIER_FLAGS = {
    "cmd": 1 << 20, "command": 1 << 20,
    "shift": 1 << 17,
    "alt": 1 << 19, "option": 1 << 19,
    "ctrl": 1 << 18, "control": 1 << 18,
}
_KEY_CODES = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7,
    "c": 8, "v": 9, "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "t": 17,
    "y": 16, "o": 31, "u": 32, "i": 34, "p": 35, "l": 37, "j": 38, "k": 40,
    "n": 45, "m": 46,
    "return": 36, "enter": 36, "tab": 48, "space": 49, "escape": 53, "esc": 53,
    "left": 123, "right": 124, "down": 125, "up": 126,
}
```

Add the method to `MacOSHID`:

```python
    def key_combo(self, keys) -> None:
        keys = tuple(str(k).lower() for k in keys)
        mods = [k for k in keys if k in _MODIFIER_FLAGS]
        mains = [k for k in keys if k not in _MODIFIER_FLAGS]
        for k in keys:
            if k not in _MODIFIER_FLAGS and k not in _KEY_CODES:
                raise ValueError(f"unknown key: {k}")
        if len(mains) != 1:
            raise ValueError("key_combo needs exactly one non-modifier key")
        self.events.append(("key_combo", keys))
        if self.dry_run:
            return
        Q = self._Q
        flags = 0
        for m in mods:
            flags |= _MODIFIER_FLAGS[m]
        code = _KEY_CODES[mains[0]]
        for down in (True, False):
            event = Q.CGEventCreateKeyboardEvent(None, code, down)
            Q.CGEventSetFlags(event, flags)
            Q.CGEventPost(Q.kCGHIDEventTap, event)
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_hid.py -q` → PASS (8 tests).

- [ ] **Step 5: Commit**

```bash
git add handos/hid/base.py handos/hid/macos.py tests/test_hid.py
git commit -m "feat: add cgevent keyboard chord injection"
```

---

## Task 9: ActionDispatcher, ModeManager, and when: gating

**Files:** Create `handos/dsl/dispatcher.py`; Test `tests/test_dispatcher.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_dispatcher.py`:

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


def test_click_action_emits_button_pair():
    hid = MacOSHID(dry_run=True)
    d = ActionDispatcher(hid)
    d.dispatch(_rule("c", Action("click", {"button": "left"})))
    assert ("click", "left", True) in hid.events
    assert ("click", "left", False) in hid.events


def test_key_combo_action():
    hid = MacOSHID(dry_run=True)
    d = ActionDispatcher(hid)
    d.dispatch(_rule("k", Action("key_combo", {"keys": ["cmd", "shift", "a"]})))
    assert ("key_combo", ("cmd", "shift", "a")) in hid.events


def test_switch_mode_updates_mode_manager():
    hid = MacOSHID(dry_run=True)
    d = ActionDispatcher(hid)
    d.dispatch(_rule("m", Action("switch_mode", {"target": "scroll"})))
    assert d.current_mode == "scroll"


def test_control_actions_set_control_state():
    hid = MacOSHID(dry_run=True)
    d = ActionDispatcher(hid)
    d.dispatch(_rule("p", Action("cursor_control")))
    assert d.control == "cursor"
    d.dispatch(_rule("s", Action("scroll_control")))
    assert d.control == "scroll"


def test_when_clause_blocks_when_app_mismatches():
    hid = MacOSHID(dry_run=True)
    d = ActionDispatcher(hid, active_app=lambda: "com.apple.Safari")
    rule = _rule("z", Action("key_combo", {"keys": ["cmd", "a"]}),
                 when=WhenClause(active_app="us.zoom.xos"))
    assert d.dispatch(rule) is False
    assert not hid.events


def test_when_clause_allows_when_app_matches():
    hid = MacOSHID(dry_run=True)
    d = ActionDispatcher(hid, active_app=lambda: "us.zoom.xos")
    rule = _rule("z", Action("key_combo", {"keys": ["cmd", "a"]}),
                 when=WhenClause(active_app="us.zoom.xos"))
    assert d.dispatch(rule) is True
    assert ("key_combo", ("cmd", "a")) in hid.events


def test_shell_action_uses_injected_runner():
    hid = MacOSHID(dry_run=True)
    calls = []
    d = ActionDispatcher(hid, shell_runner=calls.append)
    d.dispatch(_rule("sh", Action("shell", {"command": "open -a Calculator"})))
    assert calls == ["open -a Calculator"]
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_dispatcher.py -q` → FAIL.

- [ ] **Step 3: Write the implementation**

Create `handos/dsl/dispatcher.py`:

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


class ActionDispatcher:
    """Applies when:/mode gating and drives the HID for a matched rule."""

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
        self.control: str | None = None
        self._active_app = active_app
        self._shell_runner = shell_runner

    def dispatch(self, rule: GestureRule) -> bool:
        if rule.when and rule.when.active_app is not None:
            if self._active_app() != rule.when.active_app:
                return False
        self._apply(rule.action.type, rule.action.params)
        return True

    def _apply(self, atype: str, params: dict) -> None:
        if atype == "cursor_control":
            self.control = "cursor"
        elif atype == "scroll_control":
            self.control = "scroll"
        elif atype == "click":
            button = params.get("button", "left")
            self.hid.click(button, True)
            self.hid.click(button, False)
        elif atype == "drag_start":
            self.control = "drag"
            self.hid.click(params.get("button", "left"), True)
        elif atype == "key_combo":
            self.hid.key_combo(params["keys"])
        elif atype == "switch_mode":
            self.current_mode = params["target"]
            self.control = None
        elif atype == "shell":
            self._shell_runner(params["command"])
        else:
            raise ValueError(f"unhandled action type: {atype}")
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_dispatcher.py -q` → PASS (7 tests).

- [ ] **Step 5: Commit**

```bash
git add handos/dsl/dispatcher.py tests/test_dispatcher.py
git commit -m "feat: add action dispatcher with when and mode gating"
```

---

## Task 10: Default config + recognition integration test

**Files:** Create `config/default_gestures.yaml`, `tests/test_recognition_core.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_recognition_core.py`:

```python
from __future__ import annotations

from pathlib import Path

import yaml

from handos.dsl.parser import parse_config
from handos.dsl.dispatcher import ActionDispatcher
from handos.recognizer.sequence import SequenceMatcher
from handos.hid.macos import MacOSHID

CONFIG = Path("config/default_gestures.yaml")


def test_default_config_parses():
    doc = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg = parse_config(doc)
    assert cfg.default_mode in cfg.modes
    assert cfg.rules


def test_pinch_tap_drives_click_end_to_end():
    doc = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg = parse_config(doc)
    hid = MacOSHID(dry_run=True)
    dispatcher = ActionDispatcher(hid, mode=cfg.default_mode)
    default_rules = [r for r in cfg.rules if r.mode == cfg.default_mode]
    matcher = SequenceMatcher(default_rules)
    frames = [(set(), 0), ({"PINCH"}, 10), ({"PINCH"}, 150), (set(), 160)]
    for prims, t in frames:
        for rule in matcher.update(set(prims), t):
            dispatcher.dispatch(rule)
    assert ("click", "left", True) in hid.events
    assert ("click", "left", False) in hid.events
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_recognition_core.py -q` → FAIL (no config).

- [ ] **Step 3: Write the config**

Create `config/default_gestures.yaml`:

```yaml
settings:
  default_mode: default
  pinch_threshold: 0.05

modes:
  default:
    - name: cursor
      match: "POINT"
      action: {type: cursor_control}
    - name: left_click
      match: "PINCH hold 0..300ms"
      action: {type: click, button: left}
    - name: drag
      match: "PINCH hold 300ms"
      action: {type: drag_start}
    - name: switch_app
      match: "FIST > SWIPE_RIGHT gap 400ms"
      action: {type: key_combo, keys: [ctrl, right]}
    - name: zoom_mute
      match: "OPEN_PALM hold 400ms"
      when: {active_app: "us.zoom.xos"}
      action: {type: key_combo, keys: [cmd, shift, a]}
    - name: mission_control
      match: "OPEN_PALM hold 600ms"
      action: {type: shell, command: "open -a 'Mission Control'"}
    - name: to_scroll
      match: "L_SHAPE hold 500ms"
      action: {type: switch_mode, target: scroll_mode}
  scroll_mode:
    - name: scroll
      match: "POINT"
      action: {type: scroll_control}
    - name: to_default
      match: "L_SHAPE hold 500ms"
      action: {type: switch_mode, target: default}
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_recognition_core.py -q` → PASS (2 tests).

- [ ] **Step 5: Run the whole Plan 2 + Plan 1 suite**

Run: `python3 -m pytest tests/test_primitives.py tests/test_sequence.py tests/test_dsl.py tests/test_dispatcher.py tests/test_recognition_core.py tests/test_kalman.py tests/test_hid.py tests/test_calibration.py tests/test_cursor.py tests/test_signal_core.py -q`
Expected: all passing (Plan 1's 28 + Plan 2's ~38).

- [ ] **Step 6: Commit**

```bash
git add config/default_gestures.yaml tests/test_recognition_core.py
git commit -m "feat: add default gesture config and recognition integration test"
```

---

## Done criteria (Plan 2)

- [ ] Primitives use the spec's exact wrist-distance finger formulas; 10 classes classify; ambiguous → UNKNOWN; swipes from wrist velocity.
- [ ] Lark grammar parses gesture match-expressions into AST; config document → `GestureRule` list with modes, `when:`, and validated actions.
- [ ] `SequenceMatcher` passes all 5 spec timing cases including greedy deferral.
- [ ] HID gains keyboard chord injection; dispatcher applies when:/mode gating and drives the HID; shell + active-app are injectable for tests.
- [ ] Default config parses and a PINCH tap drives a click end-to-end.

## Post-review refinements (applied during execution)

Adversarial review surfaced fixes folded into the shipped code (one commit
`fix: address recognition-core review findings`):
- `THUMBS_UP` excludes a pinched hand (same guard as `L_SHAPE`).
- `ActionDispatcher.dispatch` gates by `rule.mode != current_mode` (the
  docstring promised mode gating; only `when:` was checked).
- `drag_start` records the held button and releases it via `release_drag()`
  before any non-drag action — prevents a system-wide stuck mouse button. The
  Plan 3 loop also calls `release_drag()` when the drag's held primitive lifts.
- `parse_config` rejects unknown primitives, `shell` without `command`, and
  inverted hold windows; sequence edge pruning handles `fall == 0.0`.

## Hands-off / later plans (Plan 3)

- The matcher/dispatcher/recognizer are wired into the live inference thread in
  Plan 3 (`main.py`), alongside the Task API pipeline and overlay.
- `_frontmost_bundle_id` (NSWorkspace) and `key_combo` live-injection are
  validated on-device in Plan 3.
- Legacy `runtime.py`, `cli.py`, `tests/test_runtime.py`, and
  `tests/test_cursor_calibration_cli.py` are removed/rewritten in Plan 3.
