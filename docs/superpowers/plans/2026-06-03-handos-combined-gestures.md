# HandOS Combined Two-Hand Gestures Implementation Plan (Phase 3, Plan D)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Recognize gestures formed by **both hands together** — starting with two-hand pinch-zoom — and let them be mapped via `hand: both` rules (e.g. spread two pinched hands apart → zoom in → Cmd +).

**Architecture:** A `TwoHandRecognizer` watches both hands; when both are pinched it emits `ZOOM_IN`/`ZOOM_OUT` events as the inter-hand distance changes by a step. The engine routes these events to `hand: both` rules (looked up by primitive) and dispatches their actions directly (each step = one action fire, like scroll steps). The parser accepts the combined primitives only for `hand: both` rules.

**Tech Stack:** NumPy, the Phase 3C multi-hand engine + DSL.

**Reference spec:** `docs/superpowers/specs/2026-06-03-handos-phase3-multihand-design.md` (Plan D).

---

## File structure (this plan)

- Modify: `handos/recognizer/primitives.py` — `COMBINED_PRIMITIVES`
- Create: `handos/recognizer/twohand.py` — `TwoHandRecognizer`
- Modify: `handos/dsl/parser.py` — accept combined primitives for `hand: both`
- Modify: `handos/engine.py` — integrate the two-hand recognizer + combined dispatch
- Modify: `config/default_gestures.yaml` — commented zoom example
- Tests: `tests/test_twohand.py`, `tests/test_dsl.py` (add), `tests/test_engine.py` (add)

Gate: full suite green.

---

## Task 1: TwoHandRecognizer

**Files:** Modify `handos/recognizer/primitives.py`; create `handos/recognizer/twohand.py`, `tests/test_twohand.py`

- [ ] **Step 1: Add the combined primitive names**

In `handos/recognizer/primitives.py`, after `ALL_PRIMITIVES`, add:

```python
COMBINED_PRIMITIVES = ("ZOOM_IN", "ZOOM_OUT")
```

- [ ] **Step 2: Write the failing test**

Create `tests/test_twohand.py`:

```python
from __future__ import annotations

from handos.recognizer.twohand import TwoHandRecognizer


def _lm(x, y):
    return type("P", (), {"x": x, "y": y, "z": 0.0})()


def _pinched_hand_at(cx):
    # A pinched hand (thumb tip touching index tip) centered near x=cx.
    p = [_lm(cx, 0.5) for _ in range(21)]
    p[8] = _lm(cx, 0.5)        # index tip
    p[4] = _lm(cx + 0.005, 0.5)  # thumb tip ~ on index tip => pinched
    return p


def _open_hand_at(cx):
    p = [_lm(cx, 0.5) for _ in range(21)]
    p[8] = _lm(cx, 0.2)        # index extended away
    p[4] = _lm(cx - 0.2, 0.5)  # thumb far from index => not pinched
    return p


def test_spreading_pinched_hands_emits_zoom_in():
    r = TwoHandRecognizer(step=0.04)
    left = _pinched_hand_at(0.4)
    r.update(left, _pinched_hand_at(0.5))      # establish reference
    events = r.update(left, _pinched_hand_at(0.62))  # right moved +0.12 apart
    assert events.count("ZOOM_IN") >= 2
    assert "ZOOM_OUT" not in events


def test_closing_pinched_hands_emits_zoom_out():
    r = TwoHandRecognizer(step=0.04)
    r.update(_pinched_hand_at(0.3), _pinched_hand_at(0.7))
    events = r.update(_pinched_hand_at(0.45), _pinched_hand_at(0.55))
    assert events.count("ZOOM_OUT") >= 2


def test_no_events_when_not_both_pinched():
    r = TwoHandRecognizer(step=0.04)
    r.update(_pinched_hand_at(0.4), _pinched_hand_at(0.5))
    events = r.update(_open_hand_at(0.4), _pinched_hand_at(0.7))  # left not pinched
    assert events == []
```

- [ ] **Step 3: Write the implementation**

Create `handos/recognizer/twohand.py`:

```python
from __future__ import annotations

import numpy as np

from ..constants import DEFAULT_PINCH_THRESHOLD
from .primitives import INDEX_TIP, _xy, pinch_distance


class TwoHandRecognizer:
    """Emits ZOOM_IN/ZOOM_OUT events as two pinched hands spread or close.

    While both hands are pinched, each `step` of change in the inter-hand
    distance emits one event (so a wide spread emits several, like scroll
    steps). Resets when either hand stops pinching or a hand is absent."""

    def __init__(
        self,
        pinch_threshold: float = DEFAULT_PINCH_THRESHOLD,
        step: float = 0.04,
    ) -> None:
        self.pinch_threshold = float(pinch_threshold)
        self.step = float(step)
        self._ref: float | None = None

    def reset(self) -> None:
        self._ref = None

    def update(self, left_landmarks, right_landmarks) -> list[str]:
        if left_landmarks is None or right_landmarks is None:
            self._ref = None
            return []
        both_pinched = (
            pinch_distance(left_landmarks) <= self.pinch_threshold
            and pinch_distance(right_landmarks) <= self.pinch_threshold
        )
        if not both_pinched:
            self._ref = None
            return []
        dist = float(
            np.linalg.norm(_xy(left_landmarks, INDEX_TIP) - _xy(right_landmarks, INDEX_TIP))
        )
        if self._ref is None:
            self._ref = dist
            return []
        events: list[str] = []
        while dist - self._ref >= self.step:
            events.append("ZOOM_IN")
            self._ref += self.step
        while self._ref - dist >= self.step:
            events.append("ZOOM_OUT")
            self._ref -= self.step
        return events


__all__ = ["TwoHandRecognizer"]
```

- [ ] **Step 4: Run + commit**

Run: `python3 -m pytest tests/test_twohand.py -q` → PASS (3 tests).

```bash
git add handos/recognizer/primitives.py handos/recognizer/twohand.py tests/test_twohand.py
git commit -m "feat: add two-hand zoom recognizer"
```

---

## Task 2: Parser accepts combined primitives for `hand: both`

**Files:** Modify `handos/dsl/parser.py`; Test `tests/test_dsl.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_dsl.py`:

```python
def test_both_hand_rule_accepts_combined_primitive():
    cfg = parse_config({"modes": {"default": [
        {"match": "ZOOM_IN", "hand": "both",
         "action": {"type": "key_combo", "keys": ["cmd", "equal"]}},
    ]}})
    assert cfg.rules[0].hand == "both"
    assert cfg.rules[0].sequence == ("ZOOM_IN",)


def test_both_hand_rule_rejects_regular_primitive():
    with pytest.raises(GestureSyntaxError):
        parse_config({"modes": {"default": [
            {"match": "POINT", "hand": "both", "action": {"type": "cursor_control"}},
        ]}})


def test_regular_rule_rejects_combined_primitive():
    with pytest.raises(GestureSyntaxError):
        parse_config({"modes": {"default": [
            {"match": "ZOOM_IN", "action": {"type": "cursor_control"}},
        ]}})
```

Note: `equal` must be a known key — see Task 2 Step 3 (add it to the HID key
table) if `key_combo` validation needs it. For this DSL test, `keys` only needs
to be non-empty (the parser does not validate key names), so it passes as-is.

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_dsl.py -k both_hand -q` → FAIL.

- [ ] **Step 3: Implement**

In `handos/dsl/parser.py`, import the combined set and validate per-hand. Change
the import of `ALL_PRIMITIVES`:

```python
from ..recognizer.primitives import ALL_PRIMITIVES, COMBINED_PRIMITIVES
```

In `_build_rule`, replace the unknown-primitive check with a hand-aware one
(after `hand` is parsed):

```python
    allowed = set(COMBINED_PRIMITIVES) if hand == "both" else set(ALL_PRIMITIVES)
    unknown = [p for p in match.sequence if p not in allowed]
    if unknown:
        kind = "combined" if hand == "both" else "single-hand"
        raise GestureSyntaxError(
            f"{mode}[{index}] uses non-{kind} primitive(s): {unknown}"
        )
```

(Make sure `hand` is parsed before this check; move the `hand = ...` parse above
it if needed.)

To support the `cmd+=` zoom mapping, add `"equal"` and `"minus"` to the HID key
table in `handos/hid/macos.py` `_KEY_CODES`:

```python
    "equal": 24, "minus": 27,
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_dsl.py tests/test_hid.py -q` → PASS.

- [ ] **Step 5: Commit**

```bash
git add handos/dsl/parser.py handos/hid/macos.py tests/test_dsl.py
git commit -m "feat: accept combined primitives for both-hand rules"
```

---

## Task 3: Engine integration

**Files:** Modify `handos/engine.py`; Test `tests/test_engine.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_engine.py`:

```python
def _pinched_at(cx):
    p = [_lm(cx, 0.5) for _ in range(21)]
    p[8] = _lm(cx, 0.5)
    p[4] = _lm(cx + 0.005, 0.5)
    return p


def test_two_hand_spread_fires_zoom_in():
    cfg = parse_config({"settings": {"default_mode": "default"}, "modes": {"default": [
        {"name": "zoom_in", "match": "ZOOM_IN", "hand": "both",
         "action": {"type": "key_combo", "keys": ["cmd", "equal"]}},
    ]}})
    hid = MacOSHID(dry_run=True)
    engine = MultiHandEngine(cfg, ActionDispatcher(hid, mode="default"), hid,
                             screen_size=(1000, 800))
    engine.process([HandFrame("left", _pinched_at(0.4)),
                    HandFrame("right", _pinched_at(0.5))], 0.0)        # reference
    engine.process([HandFrame("left", _pinched_at(0.35)),
                    HandFrame("right", _pinched_at(0.65))], 1 / 30)    # spread apart
    assert ("key_combo", ("cmd", "equal")) in hid.events
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_engine.py -k zoom -q` → FAIL.

- [ ] **Step 3: Implement**

In `handos/engine.py`:

Add the import:

```python
from .recognizer.twohand import TwoHandRecognizer
```

In `MultiHandEngine.__init__`, create the recognizer:

```python
        self.twohand = TwoHandRecognizer()
```

Add a helper to collect `hand: both` rules for the current mode, keyed by their
primitive:

```python
    def _combined_rules(self) -> dict:
        out: dict[str, list] = {}
        for r in self.rules:
            if r.mode == self._mode and r.hand == "both" and r.sequence:
                out.setdefault(r.sequence[-1], []).append(r)
        return out
```

In `process()`, after the per-hand loop and before `self._arbitrate(...)`, run
the combined recognizer when both hands are present:

```python
        if "left" in present and "right" in present:
            events = self.twohand.update(
                present["left"].landmarks, present["right"].landmarks
            )
            combined = self._combined_rules()
            for event in events:
                for rule in combined.get(event, []):
                    self.dispatcher.dispatch(rule)
                    self._last_action = rule.action.type
        else:
            self.twohand.reset()
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_engine.py -q` → PASS.

- [ ] **Step 5: Add a commented zoom example + run full suite**

In `config/default_gestures.yaml`, under the advanced-examples comment block, add:

```yaml
# Two-handed zoom (pinch both hands, spread/close to zoom):
#   - name: zoom_in
#     match: "ZOOM_IN"
#     hand: both
#     action: {type: key_combo, keys: [cmd, equal]}
#   - name: zoom_out
#     match: "ZOOM_OUT"
#     hand: both
#     action: {type: key_combo, keys: [cmd, minus]}
```

Run: `python3 -m pytest -q` → all green.

- [ ] **Step 6: Commit**

```bash
git add handos/engine.py config/default_gestures.yaml tests/test_engine.py
git commit -m "feat: dispatch combined two-hand gestures in the engine"
```

---

## Done criteria (Plan D)

- [ ] `TwoHandRecognizer` emits ZOOM_IN/ZOOM_OUT as two pinched hands spread/close, by step; resets when not both-pinched.
- [ ] `hand: both` rules accept combined primitives (and reject single-hand ones, and vice-versa).
- [ ] The engine runs the two-hand recognizer when both hands are present and dispatches matching `hand: both` rules; `key_combo` supports `equal`/`minus`.
- [ ] Full suite green; commented zoom example in the default config.

## On-device validation
- Uncomment the zoom rules in `~/.handos/handos.yaml`. Pinch both hands, then
  spread them apart → Cmd+= (zoom in); bring them together → Cmd+- (zoom out).
- Tune `step` (in `TwoHandRecognizer`) if zoom feels too fast/slow.
