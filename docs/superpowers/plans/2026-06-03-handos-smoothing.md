# HandOS Pointer Smoothing Implementation Plan (Phase 3, Plan A)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reduce cursor shakiness by adding a One-Euro filter as the cursor smoother (adaptive: heavy smoothing when the hand is slow, responsive when fast), make the smoother and its parameters configurable, and tune the defaults.

**Architecture:** A pure `OneEuroFilter` (per-axis) lives in `handos/filters.py`. `CursorTracker` selects its smoother — `"oneeuro"` (new default) or `"kalman"` (the existing `AdaptiveKalman`, kept as a tested component and for the swipe/velocity path). Cursor settings (`smoothing`, `min_cutoff`, `beta`, `deadzone_px`) come from the YAML `settings.cursor` block, which the parser now surfaces and `build_engine` forwards.

**Tech Stack:** Python `math`, NumPy, the Phase 1 cursor/engine/DSL.

**Reference spec:** `docs/superpowers/specs/2026-06-03-handos-phase3-multihand-design.md` (Plan A).

**Why One-Euro:** it's the standard low-latency jitter filter for noisy interactive pointers — its cutoff frequency rises with speed, so it removes jitter when you hold still without adding lag when you move. Fixed-gain Kalman trades one for the other.

---

## File structure (this plan)

- Modify: `handos/constants.py` — One-Euro defaults
- Create: `handos/filters.py` — `OneEuroFilter`
- Modify: `handos/dsl/parser.py` — surface `settings` on `ParsedConfig`
- Modify: `handos/cursor.py` — selectable smoother
- Modify: `handos/engine.py`, `handos/main.py` — thread cursor settings through
- Tests: `tests/test_filters.py`, `tests/test_cursor.py` (add), `tests/test_dsl.py` (add)

Gate: this plan's test files plus the full suite green.

---

## Task 1: OneEuroFilter

**Files:** Modify `handos/constants.py`; create `handos/filters.py`, `tests/test_filters.py`

- [ ] **Step 1: Add constants**

Append to `handos/constants.py` (add names to `__all__`):

```python
DEFAULT_CURSOR_SMOOTHING = "oneeuro"
DEFAULT_ONEEURO_MIN_CUTOFF = 1.0
DEFAULT_ONEEURO_BETA = 0.5
DEFAULT_ONEEURO_D_CUTOFF = 1.0
```

- [ ] **Step 2: Write the failing test**

Create `tests/test_filters.py`:

```python
from __future__ import annotations

import numpy as np

from handos.filters import OneEuroFilter


def test_first_sample_passes_through():
    f = OneEuroFilter()
    assert f.filter(0.5, dt=1 / 30) == 0.5


def test_reduces_jitter_on_static_signal():
    rng = np.random.default_rng(0)
    noisy = 0.5 + rng.normal(0, 0.02, 200)
    f = OneEuroFilter(min_cutoff=1.0, beta=0.5)
    out = np.array([f.filter(float(x), dt=1 / 30) for x in noisy])
    # Filtered signal is far less jittery than the raw noise (after warmup).
    assert np.std(out[20:]) < np.std(noisy[20:]) * 0.6


def test_tracks_a_ramp_without_large_lag():
    f = OneEuroFilter(min_cutoff=1.0, beta=0.5)
    out = None
    for i in range(60):
        out = f.filter(0.1 + 0.01 * i, dt=1 / 30)
    # After a steady ramp the output is close to the latest input (~0.69).
    assert abs(out - 0.69) < 0.05


def test_reset_clears_state():
    f = OneEuroFilter()
    f.filter(0.2, dt=1 / 30)
    f.reset()
    assert f.filter(0.9, dt=1 / 30) == 0.9
```

- [ ] **Step 3: Run to verify it fails**

Run: `python3 -m pytest tests/test_filters.py -q` → FAIL.

- [ ] **Step 4: Write the implementation**

Create `handos/filters.py`:

```python
from __future__ import annotations

import math

from .constants import (
    DEFAULT_ONEEURO_BETA,
    DEFAULT_ONEEURO_D_CUTOFF,
    DEFAULT_ONEEURO_MIN_CUTOFF,
)


class OneEuroFilter:
    """One-Euro low-pass filter for a single scalar stream.

    The smoothing cutoff rises with the signal's speed (via `beta`), so the
    filter removes jitter when the input is slow/static without adding lag when
    it moves quickly. See Casiez et al., "1€ Filter" (CHI 2012)."""

    def __init__(
        self,
        min_cutoff: float = DEFAULT_ONEEURO_MIN_CUTOFF,
        beta: float = DEFAULT_ONEEURO_BETA,
        d_cutoff: float = DEFAULT_ONEEURO_D_CUTOFF,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: float | None = None
        self._dx_prev = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def filter(self, x: float, dt: float) -> float:
        x = float(x)
        if dt <= 0:
            dt = 1.0 / 30.0
        if self._x_prev is None:
            self._x_prev = x
            return x
        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0


__all__ = ["OneEuroFilter"]
```

- [ ] **Step 5: Run + commit**

Run: `python3 -m pytest tests/test_filters.py -q` → PASS (4 tests).

```bash
git add handos/constants.py handos/filters.py tests/test_filters.py
git commit -m "feat: add one-euro filter"
```

---

## Task 2: Surface `settings` on ParsedConfig

**Files:** Modify `handos/dsl/parser.py`; Test `tests/test_dsl.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_dsl.py`:

```python
def test_parse_config_exposes_settings():
    cfg = parse_config({
        "settings": {"cursor": {"smoothing": "oneeuro", "beta": 0.7}},
        "modes": {"default": [
            {"match": "POINT", "action": {"type": "cursor_control"}},
        ]},
    })
    assert cfg.settings["cursor"]["smoothing"] == "oneeuro"
    assert cfg.settings["cursor"]["beta"] == 0.7


def test_parse_config_settings_defaults_to_empty():
    cfg = parse_config({"modes": {"default": [
        {"match": "POINT", "action": {"type": "cursor_control"}},
    ]}})
    assert cfg.settings == {}
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_dsl.py -k settings -q` → FAIL.

- [ ] **Step 3: Implement**

In `handos/dsl/parser.py`, add `settings` to `ParsedConfig`:

```python
@dataclass(frozen=True)
class ParsedConfig:
    default_mode: str
    modes: tuple[str, ...]
    rules: tuple[GestureRule, ...]
    settings: dict = None  # populated by parse_config; see __post_init__
```

Since the dataclass is frozen, set it via the constructor instead of a default.
Change the `return ParsedConfig(...)` line at the end of `parse_config` to pass
settings (and make the field required, no default):

```python
@dataclass(frozen=True)
class ParsedConfig:
    default_mode: str
    modes: tuple[str, ...]
    rules: tuple[GestureRule, ...]
    settings: dict
```

and in `parse_config`, where `settings = document.get("settings") or {}` is
already computed, change the final return to:

```python
    return ParsedConfig(default_mode, mode_names, tuple(rules), dict(settings))
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_dsl.py -q` → PASS. (Any other construction of
`ParsedConfig` in the codebase/tests must now pass `settings`; search with
`grep -rn "ParsedConfig(" handos tests` and fix call sites to pass `{}` if any
exist — there should be none outside `parse_config`.)

- [ ] **Step 5: Commit**

```bash
git add handos/dsl/parser.py tests/test_dsl.py
git commit -m "feat: surface settings dict on parsed config"
```

---

## Task 3: Selectable smoother in CursorTracker

**Files:** Rewrite `handos/cursor.py`; Test `tests/test_cursor.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_cursor.py`:

```python
def test_oneeuro_is_default_and_smooths():
    hid = MacOSHID(dry_run=True)
    tracker = CursorTracker(
        hid, _identity_affine(1000, 800), screen_size=(1000, 800), deadzone_px=0.0,
    )
    assert tracker.smoothing == "oneeuro"
    # Jittery input around a point -> output varies less than the raw input.
    import numpy as np
    rng = np.random.default_rng(0)
    outs = []
    for _ in range(60):
        jx = 0.5 + float(rng.normal(0, 0.02))
        jy = 0.5 + float(rng.normal(0, 0.02))
        outs.append(tracker._smooth(jx, jy, dt=1 / 30))
    xs = [o[0] for o in outs[20:]]
    assert np.std(xs) < 0.02  # smoothed below the input jitter std


def test_kalman_smoother_still_available():
    hid = MacOSHID(dry_run=True)
    tracker = CursorTracker(
        hid, _identity_affine(1000, 800), screen_size=(1000, 800),
        smoothing="kalman", measurement_noise=0.01,
    )
    assert tracker.smoothing == "kalman"
    for i in range(10):
        tracker.update(_hand((0.3 + 0.02 * i, 0.5)), dt=1 / 30)
    assert any(e[0] == "move" for e in hid.events)
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_cursor.py -k "oneeuro or kalman_smoother" -q` → FAIL.

- [ ] **Step 3: Rewrite CursorTracker**

Replace the contents of `handos/cursor.py` with:

```python
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .calibration import apply_affine
from .constants import (
    DEFAULT_CURSOR_LANDMARK,
    DEFAULT_CURSOR_SMOOTHING,
    DEFAULT_DEADZONE_PX,
    DEFAULT_MEASUREMENT_NOISE,
    DEFAULT_ONEEURO_BETA,
    DEFAULT_ONEEURO_MIN_CUTOFF,
    DEFAULT_PROCESS_NOISE,
    DEFAULT_SCREEN_SIZE,
    DEFAULT_VELOCITY_THRESHOLD,
)
from .filters import OneEuroFilter
from .kalman import AdaptiveKalman


class CursorTracker:
    """Map a fingertip landmark to absolute, calibrated HID cursor movement,
    smoothing with a One-Euro filter (default) or the AdaptiveKalman."""

    def __init__(
        self,
        hid: Any,
        matrix: Any | None = None,
        *,
        screen_size: tuple[int, int] | None = None,
        smoothing: str = DEFAULT_CURSOR_SMOOTHING,
        min_cutoff: float = DEFAULT_ONEEURO_MIN_CUTOFF,
        beta: float = DEFAULT_ONEEURO_BETA,
        velocity_threshold: float = DEFAULT_VELOCITY_THRESHOLD,
        process_noise: float = DEFAULT_PROCESS_NOISE,
        measurement_noise: float = DEFAULT_MEASUREMENT_NOISE,
        deadzone_px: float = DEFAULT_DEADZONE_PX,
        cursor_landmark: int = DEFAULT_CURSOR_LANDMARK,
    ) -> None:
        self.hid = hid
        self.matrix = None if matrix is None else np.asarray(matrix, dtype=float)
        self.screen_size = screen_size or DEFAULT_SCREEN_SIZE
        self.deadzone_px = float(deadzone_px)
        self.cursor_landmark = int(cursor_landmark)
        self.smoothing = smoothing if smoothing in ("oneeuro", "kalman") else "oneeuro"
        self._min_cutoff = float(min_cutoff)
        self._beta = float(beta)
        self._vt = float(velocity_threshold)
        self._pn = float(process_noise)
        self._mn = float(measurement_noise)
        self.active = True
        self.last_residual_px = 0.0
        self._last_screen: tuple[float, float] | None = None
        self._build_smoother()

    def _build_smoother(self) -> None:
        if self.smoothing == "oneeuro":
            self._fx = OneEuroFilter(self._min_cutoff, self._beta)
            self._fy = OneEuroFilter(self._min_cutoff, self._beta)
            self._kalman = None
        else:
            self._fx = self._fy = None
            self._kalman = AdaptiveKalman(
                velocity_threshold=self._vt,
                process_noise=self._pn,
                measurement_noise=self._mn,
            )

    def _smooth(self, mx: float, my: float, dt: float) -> tuple[float, float]:
        if self.smoothing == "oneeuro":
            return self._fx.filter(mx, dt), self._fy.filter(my, dt)
        out = self._kalman.update((mx, my), dt)
        return float(out[0]), float(out[1])

    def set_active(self, active: bool) -> None:
        active = bool(active)
        if active == self.active:
            return
        self.active = active
        self.reset()

    def set_cursor_landmark(self, index: int) -> None:
        if int(index) == self.cursor_landmark:
            return
        self.cursor_landmark = int(index)
        self.reset()

    def reset(self) -> None:
        self._last_screen = None
        self._build_smoother()

    def update(
        self, landmarks: Any, dt: float, *, dragging: bool = False
    ) -> tuple[float, float] | None:
        if not self.active:
            return None
        point = landmarks[self.cursor_landmark]
        mx = float(point.x if hasattr(point, "x") else point[0])
        my = float(point.y if hasattr(point, "y") else point[1])
        smoothed = self._smooth(mx, my, dt)
        screen = self._to_screen(smoothed)
        raw_screen = self._to_screen((mx, my))
        self.last_residual_px = float(
            math.hypot(screen[0] - raw_screen[0], screen[1] - raw_screen[1])
        )
        if self._last_screen is not None:
            dx = screen[0] - self._last_screen[0]
            dy = screen[1] - self._last_screen[1]
            if math.hypot(dx, dy) < self.deadzone_px:
                return screen
        self._last_screen = screen
        self.hid.move(screen[0], screen[1], dragging=dragging)
        return screen

    def _to_screen(self, normalized) -> tuple[float, float]:
        w, h = self.screen_size
        if self.matrix is not None:
            sx, sy = apply_affine(self.matrix, normalized)
        else:
            sx, sy = float(normalized[0]) * w, float(normalized[1]) * h
        return (min(max(sx, 0.0), float(w)), min(max(sy, 0.0), float(h)))


__all__ = ["CursorTracker"]
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_cursor.py -q` → PASS (all cursor tests,
including the pre-existing ones — they construct `CursorTracker` with kwargs that
still exist; default `oneeuro` smoothing satisfies their move/deadzone/clamp
assertions). If a pre-existing assertion is too tight for One-Euro's feel, prefer
adjusting that test's tolerance minimally over changing the filter defaults.

- [ ] **Step 5: Commit**

```bash
git add handos/cursor.py tests/test_cursor.py
git commit -m "feat: add selectable one-euro cursor smoother"
```

---

## Task 4: Thread cursor settings from config

**Files:** Modify `handos/engine.py`, `handos/main.py`; Test `tests/test_engine.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_engine.py`:

```python
def test_engine_passes_cursor_settings_to_tracker():
    cfg = parse_config({
        "settings": {"cursor": {"smoothing": "kalman", "deadzone_px": 9}},
        "modes": {"default": [
            {"name": "c", "match": "POINT", "action": {"type": "cursor_control"}},
        ]},
    })
    hid = MacOSHID(dry_run=True)
    dispatcher = ActionDispatcher(hid, mode=cfg.default_mode)
    engine = InferenceEngine(
        cfg, dispatcher, hid, screen_size=(1000, 800),
        cursor_settings=cfg.settings.get("cursor", {}),
    )
    assert engine.cursor.smoothing == "kalman"
    assert engine.cursor.deadzone_px == 9.0
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_engine.py -k cursor_settings -q` → FAIL.

- [ ] **Step 3: Implement**

In `handos/engine.py`, add a keyword-only `cursor_settings: dict | None = None`
parameter to `InferenceEngine.__init__` (near `matrix`), and build the cursor
from it. Replace the cursor construction line
`self.cursor = CursorTracker(hid, matrix, screen_size=screen_size)` with:

```python
        cs = cursor_settings or {}
        self.cursor = CursorTracker(
            hid, matrix, screen_size=screen_size,
            smoothing=cs.get("smoothing", DEFAULT_CURSOR_SMOOTHING),
            min_cutoff=float(cs.get("min_cutoff", DEFAULT_ONEEURO_MIN_CUTOFF)),
            beta=float(cs.get("beta", DEFAULT_ONEEURO_BETA)),
            deadzone_px=float(cs.get("deadzone_px", DEFAULT_DEADZONE_PX)),
        )
```

Add the needed imports to `engine.py`:

```python
from .constants import (
    DEFAULT_COAST_FRAMES,
    DEFAULT_CURSOR_SMOOTHING,
    DEFAULT_DEADZONE_PX,
    DEFAULT_ONEEURO_BETA,
    DEFAULT_ONEEURO_MIN_CUTOFF,
)
```

(replace the existing `from .constants import DEFAULT_COAST_FRAMES` line).

In `handos/main.py`, in `build_engine`, pass the cursor settings from the config
through. Change the `InferenceEngine(...)` construction to include:

```python
        cursor_settings=getattr(config, "settings", {}).get("cursor", {}),
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_engine.py tests/test_main.py -q` → PASS.

- [ ] **Step 5: Run the full suite + commit**

Run: `python3 -m pytest -q` → all green.

```bash
git add handos/engine.py handos/main.py tests/test_engine.py
git commit -m "feat: thread cursor smoothing settings from config"
```

---

## Done criteria (Plan A)

- [ ] `OneEuroFilter` reduces jitter on a static signal and tracks a ramp without large lag.
- [ ] `CursorTracker` defaults to One-Euro smoothing, supports `"kalman"`, and exposes `min_cutoff`/`beta`/`deadzone_px`.
- [ ] `ParsedConfig.settings` carries the YAML `settings`; `build_engine` forwards `settings.cursor` to the cursor.
- [ ] Full suite green.

## On-device validation & config
- Add to `~/.handos/handos.yaml` under `settings:` to tune feel:
  ```yaml
  settings:
    default_mode: default
    cursor:
      smoothing: oneeuro   # or "kalman"
      min_cutoff: 1.0      # lower = smoother (more lag) when slow
      beta: 0.5            # higher = more responsive when moving fast
      deadzone_px: 4
  ```
- `handos start --debug` and compare smoothness; raise `beta` if it feels laggy,
  lower `min_cutoff` if it still jitters when you hold still.
