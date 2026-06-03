# HandOS Signal Core Implementation Plan (Phase 1, Plan 1 of 3)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the signal path that turns a noisy normalized fingertip coordinate into smooth, calibrated, absolute macOS cursor movement plus pixel-unit scroll with dt-normalized momentum — all testable headless behind a dry-run HID seam.

**Architecture:** Two from-scratch NumPy Kalman filters (constant-velocity and constant-acceleration) behind a velocity-driven `AdaptiveKalman` selector that migrates shared state on switch. An `AbstractHID` interface with a Quartz `CGEvent` macOS implementation (mouse move/click/pixel-scroll) plus a stateful `ScrollMomentum` that emits decaying scroll ticks. A `cv2.estimateAffinePartial2D` calibration mapping camera-normalized coordinates to screen points. A `CursorTracker` that wires Kalman → affine → deadzone → HID.

**Tech Stack:** Python 3.12, NumPy, OpenCV (`cv2.estimateAffinePartial2D`), PyObjC `Quartz` (`CGEventCreateMouseEvent`, `CGEventCreateScrollWheelEvent`, `CGDisplayBounds`). No filterpy. No PyAutoGUI/pynput. CGEvent is import-guarded so all logic tests run headless via `dry_run`.

**Reference spec:** `docs/superpowers/specs/2026-06-03-handos-realtime-core-design.md`

**Reuse note:** The existing `handos/kalman.py` (`FingertipKalman`) holds correct CV process-noise math we adapt for `KalmanCV`. The existing `handos/hid_device.py` (IOKit) is retired in Plan 3 cleanup, not here. The existing `handos/calibration.py` save/load JSON scaffolding is replaced (perspective → affine) in Task 7.

---

## File structure (this plan)

- Create: `handos/kalman.py` (rewrite) — `KalmanCV`, `KalmanCA`, `AdaptiveKalman`
- Create: `handos/hid/__init__.py`, `handos/hid/base.py` — `AbstractHID`
- Create: `handos/hid/macos.py` — `MacOSHID`, `ScrollMomentum`, `get_main_display_size`
- Rewrite: `handos/calibration.py` — `compute_affine`, `apply_affine`, save/load 2×3
- Rewrite: `handos/cursor.py` — `CursorTracker` (absolute warp)
- Modify: `handos/constants.py` — add signal-core defaults
- Modify: `pyproject.toml` — no new runtime deps (Quartz already present); keep as-is unless noted
- Tests: `tests/test_kalman.py` (rewrite), `tests/test_hid.py` (rewrite), `tests/test_calibration.py` (new), `tests/test_cursor.py` (new)

Note: the existing `tests/test_kalman.py`, `tests/test_hid.py`, and the
`FingertipKalman`/`VirtualHIDDevice`-dependent tests
(`tests/test_kalman_benchmark.py`, `tests/test_runtime.py`,
`tests/test_cursor_calibration_cli.py`) reference symbols this plan replaces.
Those legacy tests are removed/rewritten in Plan 3 integration cleanup. To keep
this plan's commits green, run only the test files this plan creates (commands
below name them explicitly).

---

## Task 1: Constants for the signal core

**Files:**
- Modify: `handos/constants.py`

- [ ] **Step 1: Add constants**

Add these to `handos/constants.py` (after the existing cursor constants, before
`default_handos_dir`):

```python
# Signal core (Plan 1)
DEFAULT_VELOCITY_THRESHOLD = 0.35  # normalized-units/sec; CV below, CA at/above
DEFAULT_PROCESS_NOISE = 1.0
DEFAULT_MEASUREMENT_NOISE = 0.01
DEFAULT_DEADZONE_PX = 3.0
DEFAULT_INITIAL_VELOCITY_VARIANCE = 1000.0
DEFAULT_MOMENTUM_DECAY = 0.85           # per (1/30)s reference tick
DEFAULT_MOMENTUM_DURATION_S = 0.4
DEFAULT_MOMENTUM_MIN_SPEED = 0.5        # px/tick; stop momentum below this
MODEL_DT_REFERENCE = 1.0 / 30.0
```

And add each new name to the module's `__all__` list.

- [ ] **Step 2: Verify import**

Run: `python3 -c "import handos.constants as c; print(c.DEFAULT_VELOCITY_THRESHOLD, c.DEFAULT_DEADZONE_PX)"`
Expected: `0.35 3.0`

- [ ] **Step 3: Commit**

```bash
git add handos/constants.py
git commit -m "feat: add signal-core constants"
```

---

## Task 2: KalmanCV — constant-velocity filter

**Files:**
- Create/Rewrite: `handos/kalman.py`
- Test: `tests/test_kalman.py`

- [ ] **Step 1: Write the failing test**

Replace the contents of `tests/test_kalman.py` with (this file accumulates more
tests in later tasks):

```python
from __future__ import annotations

import numpy as np
import pytest

from handos.kalman import KalmanCV


def _circle(n=120, radius=0.3, center=(0.5, 0.5), revolutions=1.0):
    t = np.linspace(0.0, 2.0 * np.pi * revolutions, n)
    x = center[0] + radius * np.cos(t)
    y = center[1] + radius * np.sin(t)
    return np.stack([x, y], axis=1)


def _rmse(a, b):
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def test_cv_initializes_to_first_measurement():
    f = KalmanCV()
    out = f.update((0.2, 0.7), dt=1 / 30)
    assert out == pytest.approx([0.2, 0.7], abs=1e-9)
    assert f.velocity == pytest.approx([0.0, 0.0], abs=1e-9)


def test_cv_reduces_noise_rmse_on_circle():
    truth = _circle()
    rng = np.random.default_rng(0)
    noisy = truth + rng.normal(0.0, 0.01, truth.shape)
    f = KalmanCV(process_noise=1.0, measurement_noise=0.01)
    filtered = np.array([f.update(tuple(p), dt=1 / 30) for p in noisy])
    # Compare from frame 10 onward to allow convergence.
    assert _rmse(filtered[10:], truth[10:]) < _rmse(noisy[10:], truth[10:])


def test_cv_converges_within_10_frames():
    truth = _circle()
    rng = np.random.default_rng(1)
    noisy = truth + rng.normal(0.0, 0.01, truth.shape)
    f = KalmanCV(process_noise=1.0, measurement_noise=0.01)
    filtered = np.array([f.update(tuple(p), dt=1 / 30) for p in noisy])
    err = np.linalg.norm(filtered - truth, axis=1)
    assert err[10] < 0.03


def test_cv_predict_extrapolates_velocity():
    f = KalmanCV(process_noise=1.0, measurement_noise=0.001)
    for i in range(20):
        f.update((0.1 + 0.01 * i, 0.5), dt=1 / 30)
    nxt = f.predict(dt=1 / 30)
    # Moving +x, so the one-step prediction should be ahead of current x.
    assert nxt[0] > f.state[0] - 1e-9
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_kalman.py -q`
Expected: FAIL — `ImportError: cannot import name 'KalmanCV'`

- [ ] **Step 3: Write minimal implementation**

Replace the contents of `handos/kalman.py` with:

```python
from __future__ import annotations

import numpy as np

from .constants import (
    DEFAULT_INITIAL_VELOCITY_VARIANCE,
    DEFAULT_MEASUREMENT_NOISE,
    DEFAULT_PROCESS_NOISE,
)


class KalmanCV:
    """Constant-velocity Kalman filter. State vector: [x, y, vx, vy]."""

    DIM = 4

    def __init__(
        self,
        process_noise: float = DEFAULT_PROCESS_NOISE,
        measurement_noise: float = DEFAULT_MEASUREMENT_NOISE,
    ) -> None:
        self.q = float(process_noise)
        self.r = float(measurement_noise)
        self.H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        self.x: np.ndarray | None = None
        self.P: np.ndarray | None = None

    @property
    def initialized(self) -> bool:
        return self.x is not None

    @property
    def state(self) -> np.ndarray:
        return np.zeros(self.DIM) if self.x is None else self.x.copy()

    @property
    def velocity(self) -> np.ndarray:
        return np.zeros(2) if self.x is None else self.x[2:4].copy()

    def initialize(self, x: float, y: float) -> None:
        self.x = np.array([x, y, 0.0, 0.0])
        v = DEFAULT_INITIAL_VELOCITY_VARIANCE
        self.P = np.diag([1.0, 1.0, v, v])

    def _F(self, dt: float) -> np.ndarray:
        return np.array(
            [[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=float,
        )

    def _Q(self, dt: float) -> np.ndarray:
        # Continuous white-noise-acceleration (CWNA) model. The discrete
        # piecewise-constant form (dt^4/4, dt^3/2, dt^2) under-weights position
        # variance at q=1, dt=1/30 and lags on smooth paths; CWNA tracks better.
        dt2 = dt * dt
        dt3 = dt2 * dt
        return self.q * np.array(
            [
                [dt3 / 3, 0, dt2 / 2, 0],
                [0, dt3 / 3, 0, dt2 / 2],
                [dt2 / 2, 0, dt, 0],
                [0, dt2 / 2, 0, dt],
            ]
        )

    def update(self, measurement, dt: float) -> list[float]:
        z = np.asarray(measurement, dtype=float)
        if self.x is None:
            self.initialize(z[0], z[1])
            return [float(self.x[0]), float(self.x[1])]
        F = self._F(dt)
        Q = self._Q(dt)
        x_pred = F @ self.x
        P_pred = F @ self.P @ F.T + Q
        R = np.eye(2) * self.r
        S = self.H @ P_pred @ self.H.T + R
        K = P_pred @ self.H.T @ np.linalg.inv(S)
        self.x = x_pred + K @ (z - self.H @ x_pred)
        self.P = (np.eye(self.DIM) - K @ self.H) @ P_pred
        return [float(self.x[0]), float(self.x[1])]

    def predict(self, dt: float) -> list[float]:
        if self.x is None:
            return [0.0, 0.0]
        p = self._F(dt) @ self.x
        return [float(p[0]), float(p[1])]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/test_kalman.py -q`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add handos/kalman.py tests/test_kalman.py
git commit -m "feat: add constant-velocity kalman filter"
```

---

## Task 3: KalmanCA — constant-acceleration filter

**Files:**
- Modify: `handos/kalman.py`
- Test: `tests/test_kalman.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_kalman.py`:

```python
from handos.kalman import KalmanCA


def _accel_trajectory(n=120, dt=1 / 30):
    # Quadratic position => constant acceleration; CA should beat CV here.
    t = np.arange(n) * dt
    x = 0.1 + 0.2 * t + 0.5 * 0.8 * t ** 2
    y = 0.1 + 0.1 * t + 0.5 * 0.6 * t ** 2
    return np.stack([x, y], axis=1)


def test_ca_initializes_to_first_measurement():
    f = KalmanCA()
    out = f.update((0.3, 0.4), dt=1 / 30)
    assert out == pytest.approx([0.3, 0.4], abs=1e-9)


def test_ca_outperforms_cv_on_acceleration():
    truth = _accel_trajectory()
    rng = np.random.default_rng(2)
    noisy = truth + rng.normal(0.0, 0.005, truth.shape)
    cv = KalmanCV(process_noise=1.0, measurement_noise=0.005)
    ca = KalmanCA(process_noise=1.0, measurement_noise=0.005)
    f_cv = np.array([cv.update(tuple(p), dt=1 / 30) for p in noisy])
    f_ca = np.array([ca.update(tuple(p), dt=1 / 30) for p in noisy])
    assert _rmse(f_ca[15:], truth[15:]) < _rmse(f_cv[15:], truth[15:])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_kalman.py -q`
Expected: FAIL — `ImportError: cannot import name 'KalmanCA'`

- [ ] **Step 3: Write minimal implementation**

Append to `handos/kalman.py`:

```python
class KalmanCA:
    """Constant-acceleration Kalman filter. State: [x, y, vx, vy, ax, ay]."""

    DIM = 6
    # Axis index triples in (pos, vel, acc) order for x and y.
    _AXES = ((0, 2, 4), (1, 3, 5))

    def __init__(
        self,
        process_noise: float = DEFAULT_PROCESS_NOISE,
        measurement_noise: float = DEFAULT_MEASUREMENT_NOISE,
    ) -> None:
        self.q = float(process_noise)
        self.r = float(measurement_noise)
        self.H = np.zeros((2, 6))
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.x: np.ndarray | None = None
        self.P: np.ndarray | None = None

    @property
    def initialized(self) -> bool:
        return self.x is not None

    @property
    def state(self) -> np.ndarray:
        return np.zeros(self.DIM) if self.x is None else self.x.copy()

    @property
    def velocity(self) -> np.ndarray:
        return np.zeros(2) if self.x is None else self.x[2:4].copy()

    def initialize(self, x: float, y: float) -> None:
        self.x = np.array([x, y, 0.0, 0.0, 0.0, 0.0])
        v = DEFAULT_INITIAL_VELOCITY_VARIANCE
        self.P = np.diag([1.0, 1.0, v, v, v, v])

    def _F(self, dt: float) -> np.ndarray:
        h = 0.5 * dt * dt
        return np.array(
            [
                [1, 0, dt, 0, h, 0],
                [0, 1, 0, dt, 0, h],
                [0, 0, 1, 0, dt, 0],
                [0, 0, 0, 1, 0, dt],
                [0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 1],
            ],
            dtype=float,
        )

    def _Q(self, dt: float) -> np.ndarray:
        # Discrete white-noise-jerk model: per axis G = [dt^3/6, dt^2/2, dt].
        g = np.array([dt ** 3 / 6.0, dt ** 2 / 2.0, dt])
        block = self.q * np.outer(g, g)
        Q = np.zeros((6, 6))
        for axis in self._AXES:
            for i, ri in enumerate(axis):
                for j, cj in enumerate(axis):
                    Q[ri, cj] = block[i, j]
        return Q

    def update(self, measurement, dt: float) -> list[float]:
        z = np.asarray(measurement, dtype=float)
        if self.x is None:
            self.initialize(z[0], z[1])
            return [float(self.x[0]), float(self.x[1])]
        F = self._F(dt)
        Q = self._Q(dt)
        x_pred = F @ self.x
        P_pred = F @ self.P @ F.T + Q
        R = np.eye(2) * self.r
        S = self.H @ P_pred @ self.H.T + R
        K = P_pred @ self.H.T @ np.linalg.inv(S)
        self.x = x_pred + K @ (z - self.H @ x_pred)
        self.P = (np.eye(self.DIM) - K @ self.H) @ P_pred
        return [float(self.x[0]), float(self.x[1])]

    def predict(self, dt: float) -> list[float]:
        if self.x is None:
            return [0.0, 0.0]
        p = self._F(dt) @ self.x
        return [float(p[0]), float(p[1])]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/test_kalman.py -q`
Expected: PASS (6 tests)

- [ ] **Step 5: Commit**

```bash
git add handos/kalman.py tests/test_kalman.py
git commit -m "feat: add constant-acceleration kalman filter"
```

---

## Task 4: AdaptiveKalman — velocity-driven model selector with state migration

**Files:**
- Modify: `handos/kalman.py`
- Test: `tests/test_kalman.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_kalman.py`:

```python
from handos.kalman import AdaptiveKalman


def test_adaptive_starts_on_cv():
    f = AdaptiveKalman(velocity_threshold=0.35)
    f.update((0.5, 0.5), dt=1 / 30)
    assert f.active_model == "cv"


def test_adaptive_switches_to_ca_on_fast_motion():
    f = AdaptiveKalman(velocity_threshold=0.2, process_noise=1.0, measurement_noise=0.001)
    # Fast move: 0.1 normalized units per frame at 30fps => ~3.0 units/sec.
    for i in range(10):
        f.update((0.1 + 0.1 * i, 0.5), dt=1 / 30)
    assert f.active_model == "ca"


def test_adaptive_migration_preserves_position():
    f = AdaptiveKalman(velocity_threshold=0.2, process_noise=1.0, measurement_noise=0.001)
    last = None
    for i in range(10):
        last = f.update((0.1 + 0.1 * i, 0.5), dt=1 / 30)
    # Position output near the latest measurement despite the CV->CA switch.
    assert last[0] == pytest.approx(1.0, abs=0.2)
    assert last[1] == pytest.approx(0.5, abs=0.05)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_kalman.py -q`
Expected: FAIL — `ImportError: cannot import name 'AdaptiveKalman'`

- [ ] **Step 3: Write minimal implementation**

Append to `handos/kalman.py`:

```python
from .constants import DEFAULT_VELOCITY_THRESHOLD


class AdaptiveKalman:
    """Selects CV or CA by velocity magnitude, migrating shared state."""

    def __init__(
        self,
        velocity_threshold: float = DEFAULT_VELOCITY_THRESHOLD,
        process_noise: float = DEFAULT_PROCESS_NOISE,
        measurement_noise: float = DEFAULT_MEASUREMENT_NOISE,
    ) -> None:
        self.threshold = float(velocity_threshold)
        self.cv = KalmanCV(process_noise, measurement_noise)
        self.ca = KalmanCA(process_noise, measurement_noise)
        self._active = self.cv

    @property
    def active_model(self) -> str:
        return "cv" if self._active is self.cv else "ca"

    @property
    def velocity(self) -> np.ndarray:
        return self._active.velocity

    def update(self, measurement, dt: float) -> list[float]:
        out = self._active.update(measurement, dt)
        speed = float(np.linalg.norm(self._active.velocity))
        target = self.ca if speed >= self.threshold else self.cv
        if target is not self._active:
            self._migrate(self._active, target)
            self._active = target
        return out

    def predict(self, dt: float) -> list[float]:
        return self._active.predict(dt)

    @staticmethod
    def _migrate(src, dst) -> None:
        if src.x is None:
            return
        v = DEFAULT_INITIAL_VELOCITY_VARIANCE
        if dst.DIM >= src.DIM:  # CV -> CA: keep x,y,vx,vy; zero accel
            dst.x = np.zeros(dst.DIM)
            dst.x[:4] = src.x[:4]
            dst.P = np.diag([1.0, 1.0, v, v, v, v])
            dst.P[:4, :4] = src.P[:4, :4]
        else:  # CA -> CV: drop acceleration
            dst.x = src.x[:4].copy()
            dst.P = src.P[:4, :4].copy()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/test_kalman.py -q`
Expected: PASS (9 tests)

- [ ] **Step 5: Update `__all__` and commit**

Add to the bottom of `handos/kalman.py`:

```python
__all__ = ["KalmanCV", "KalmanCA", "AdaptiveKalman"]
```

```bash
git add handos/kalman.py tests/test_kalman.py
git commit -m "feat: add adaptive kalman model selector"
```

---

## Task 5: AbstractHID interface

**Files:**
- Create: `handos/hid/__init__.py`
- Create: `handos/hid/base.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_hid.py`:

```python
from __future__ import annotations

import pytest

from handos.hid.base import AbstractHID


def test_abstract_hid_cannot_instantiate():
    with pytest.raises(TypeError):
        AbstractHID()  # abstract methods unimplemented
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_hid.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'handos.hid'`

- [ ] **Step 3: Write minimal implementation**

Create `handos/hid/__init__.py`:

```python
from .base import AbstractHID

__all__ = ["AbstractHID"]
```

Create `handos/hid/base.py`:

```python
from __future__ import annotations

from abc import ABC, abstractmethod


class AbstractHID(ABC):
    """Interface for native input injection backends."""

    @abstractmethod
    def move(self, x: float, y: float, *, dragging: bool = False) -> None:
        """Move the cursor to absolute screen point (x, y) in logical points."""

    @abstractmethod
    def click(self, button: str, down: bool) -> None:
        """Press (down=True) or release (down=False) a mouse button."""

    @abstractmethod
    def scroll(self, dx: float, dy: float) -> None:
        """Emit one pixel-unit scroll event (dy>0 scrolls content up/away)."""
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/test_hid.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add handos/hid/__init__.py handos/hid/base.py tests/test_hid.py
git commit -m "feat: add abstract hid interface"
```

---

## Task 6: MacOSHID + ScrollMomentum (CGEvent, dry-run seam)

**Files:**
- Create: `handos/hid/macos.py`
- Test: `tests/test_hid.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_hid.py`:

```python
from handos.hid.macos import MacOSHID, ScrollMomentum


def test_macos_hid_dry_run_records_move():
    hid = MacOSHID(dry_run=True)
    hid.move(100.0, 200.0)
    assert hid.events[-1] == ("move", 100.0, 200.0, False)


def test_macos_hid_dry_run_click_pair():
    hid = MacOSHID(dry_run=True)
    hid.click("left", True)
    hid.click("left", False)
    assert hid.events == [("click", "left", True), ("click", "left", False)]


def test_macos_hid_rejects_unknown_button():
    hid = MacOSHID(dry_run=True)
    with pytest.raises(ValueError):
        hid.click("purple", True)


def test_scroll_momentum_decay_is_frame_rate_independent():
    # Same elapsed wall-clock at 30fps and 60fps must yield ~equal total scroll.
    def total_scroll(fps):
        hid = MacOSHID(dry_run=True)
        m = ScrollMomentum(hid, decay=0.85, min_speed=0.01, duration_s=0.4)
        m.start(0.0, 20.0)
        dt = 1.0 / fps
        steps = int(round(0.4 * fps))
        for _ in range(steps):
            m.tick(dt)
        return sum(ev[2] for ev in hid.events if ev[0] == "scroll")

    s30 = total_scroll(30)
    s60 = total_scroll(60)
    assert s30 == pytest.approx(s60, rel=0.05)


def test_scroll_momentum_stops_below_min_speed():
    hid = MacOSHID(dry_run=True)
    m = ScrollMomentum(hid, decay=0.5, min_speed=1.0, duration_s=10.0)
    m.start(0.0, 4.0)
    for _ in range(20):
        m.tick(1 / 30)
    assert not m.active
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_hid.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'handos.hid.macos'`

- [ ] **Step 3: Write minimal implementation**

Create `handos/hid/macos.py`:

```python
from __future__ import annotations

import math

from .base import AbstractHID
from ..constants import (
    DEFAULT_MOMENTUM_DECAY,
    DEFAULT_MOMENTUM_DURATION_S,
    DEFAULT_MOMENTUM_MIN_SPEED,
    DEFAULT_SCREEN_SIZE,
    MODEL_DT_REFERENCE,
)

_MOUSE_BUTTONS = {"left", "right", "middle"}


def get_main_display_size() -> tuple[float, float]:
    """Main display size in logical points; falls back to a default headless."""
    try:
        import Quartz  # type: ignore[import-not-found]
    except ImportError:
        return (float(DEFAULT_SCREEN_SIZE[0]), float(DEFAULT_SCREEN_SIZE[1]))
    bounds = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
    return (float(bounds.size.width), float(bounds.size.height))


class MacOSHID(AbstractHID):
    """Quartz CGEvent input injection. dry_run records calls for tests."""

    def __init__(self, *, dry_run: bool = False) -> None:
        self.dry_run = dry_run
        self.events: list[tuple] = []
        self._buttons: set[str] = set()
        self._Q = None
        if not dry_run:
            import Quartz  # type: ignore[import-not-found]

            self._Q = Quartz

    def move(self, x: float, y: float, *, dragging: bool = False) -> None:
        self.events.append(("move", float(x), float(y), bool(dragging)))
        if self.dry_run:
            return
        Q = self._Q
        etype = Q.kCGEventLeftMouseDragged if dragging else Q.kCGEventMouseMoved
        event = Q.CGEventCreateMouseEvent(
            None, etype, (float(x), float(y)), Q.kCGMouseButtonLeft
        )
        Q.CGEventPost(Q.kCGHIDEventTap, event)

    def click(self, button: str, down: bool) -> None:
        button = str(button).lower()
        if button not in _MOUSE_BUTTONS:
            raise ValueError("button must be left, right, or middle")
        self.events.append(("click", button, bool(down)))
        if down:
            self._buttons.add(button)
        else:
            self._buttons.discard(button)
        if self.dry_run:
            return
        Q = self._Q
        etype, cg_button = self._click_event(Q, button, down)
        pos = self._current_position(Q)
        event = Q.CGEventCreateMouseEvent(None, etype, pos, cg_button)
        Q.CGEventPost(Q.kCGHIDEventTap, event)

    def scroll(self, dx: float, dy: float) -> None:
        self.events.append(("scroll", float(dx), float(dy)))
        if self.dry_run:
            return
        Q = self._Q
        event = Q.CGEventCreateScrollWheelEvent(
            None, Q.kCGScrollEventUnitPixel, 2, int(round(dy)), int(round(dx))
        )
        Q.CGEventPost(Q.kCGHIDEventTap, event)

    @staticmethod
    def _click_event(Q, button: str, down: bool):
        table = {
            "left": (Q.kCGEventLeftMouseDown, Q.kCGEventLeftMouseUp, Q.kCGMouseButtonLeft),
            "right": (Q.kCGEventRightMouseDown, Q.kCGEventRightMouseUp, Q.kCGMouseButtonRight),
            "middle": (Q.kCGEventOtherMouseDown, Q.kCGEventOtherMouseUp, Q.kCGMouseButtonCenter),
        }
        down_type, up_type, cg_button = table[button]
        return (down_type if down else up_type), cg_button

    @staticmethod
    def _current_position(Q):
        state = Q.CGEventCreate(None)
        return Q.CGEventGetLocation(state)


class ScrollMomentum:
    """Stateful, dt-normalized scroll momentum. Ticked by the inference loop."""

    def __init__(
        self,
        hid: AbstractHID,
        *,
        decay: float = DEFAULT_MOMENTUM_DECAY,
        min_speed: float = DEFAULT_MOMENTUM_MIN_SPEED,
        duration_s: float = DEFAULT_MOMENTUM_DURATION_S,
    ) -> None:
        self.hid = hid
        self.decay = float(decay)
        self.min_speed = float(min_speed)
        self.duration_s = float(duration_s)
        self._vx = 0.0
        self._vy = 0.0
        self._elapsed = 0.0
        self.active = False

    def start(self, vx: float, vy: float) -> None:
        self._vx = float(vx)
        self._vy = float(vy)
        self._elapsed = 0.0
        self.active = math.hypot(self._vx, self._vy) >= self.min_speed

    def stop(self) -> None:
        self.active = False

    def tick(self, dt: float) -> None:
        if not self.active:
            return
        self._elapsed += dt
        if self._elapsed > self.duration_s:
            self.active = False
            return
        # Emit scroll proportional to the time slice so total displacement
        # (velocity x time) is frame-rate independent; reduces to identity at
        # the 30fps reference tick.
        emit_scale = dt / MODEL_DT_REFERENCE
        self.hid.scroll(self._vx * emit_scale, self._vy * emit_scale)
        factor = self.decay ** (dt / MODEL_DT_REFERENCE)
        self._vx *= factor
        self._vy *= factor
        if math.hypot(self._vx, self._vy) < self.min_speed:
            self.active = False


__all__ = ["MacOSHID", "ScrollMomentum", "get_main_display_size"]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/test_hid.py -q`
Expected: PASS (6 tests)

- [ ] **Step 5: Commit**

```bash
git add handos/hid/macos.py tests/test_hid.py
git commit -m "feat: add cgevent hid backend and scroll momentum"
```

---

## Task 7: Affine calibration

**Files:**
- Rewrite: `handos/calibration.py`
- Test: `tests/test_calibration.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_calibration.py`:

```python
from __future__ import annotations

import numpy as np
import pytest

from handos.calibration import (
    CalibrationError,
    apply_affine,
    compute_affine,
    load_calibration,
    save_calibration,
)


def test_compute_affine_recovers_known_similarity():
    cam = [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)]
    # scale by 1000, translate by (50, 20).
    screen = [(50 + 1000 * x, 20 + 1000 * y) for x, y in cam]
    m = compute_affine(cam, screen)
    assert m.shape == (2, 3)
    for (cx, cy), (sx, sy) in zip(cam, screen):
        ox, oy = apply_affine(m, (cx, cy))
        assert ox == pytest.approx(sx, abs=1e-3)
        assert oy == pytest.approx(sy, abs=1e-3)


def test_save_and_load_round_trip(tmp_path):
    m = np.array([[2.0, 0.0, 5.0], [0.0, 2.0, 7.0]])
    path = tmp_path / "calibration.json"
    save_calibration(m, path)
    loaded = load_calibration(path)
    assert np.allclose(loaded, m)


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(CalibrationError):
        load_calibration(tmp_path / "nope.json")


def test_compute_affine_rejects_wrong_point_count():
    with pytest.raises(CalibrationError):
        compute_affine([(0.0, 0.0)], [(1.0, 1.0)])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_calibration.py -q`
Expected: FAIL — `ImportError: cannot import name 'compute_affine'`

- [ ] **Step 3: Write minimal implementation**

Replace the contents of `handos/calibration.py` with (keep the existing
interactive `run_calibration` flow if present, but swap its transform call to
`compute_affine`; the core functions below are the required API):

```python
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .constants import default_calibration_path


class CalibrationError(RuntimeError):
    """Raised when calibration data cannot be loaded or computed."""


def calibration_path(path: str | Path | None = None) -> Path:
    if path is None:
        return default_calibration_path()
    return Path(path).expanduser()


def _validate_points(points: Any, name: str) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or values.shape[0] < 2:
        raise CalibrationError(f"{name} must be >=2 points of (x, y)")
    if not np.all(np.isfinite(values)):
        raise CalibrationError(f"{name} must contain only finite values")
    return values


def compute_affine(camera_points: Any, screen_points: Any) -> np.ndarray:
    src = _validate_points(camera_points, "camera_points")
    dst = _validate_points(screen_points, "screen_points")
    if src.shape != dst.shape:
        raise CalibrationError("camera and screen point counts must match")
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError:
        return _estimate_partial_affine_lstsq(src, dst)
    matrix, _inliers = cv2.estimateAffinePartial2D(
        src.astype(np.float32), dst.astype(np.float32)
    )
    if matrix is None:
        raise CalibrationError("estimateAffinePartial2D failed (degenerate points)")
    return _validate_matrix(matrix)


def _estimate_partial_affine_lstsq(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    # Partial affine = [[a, -b, tx], [b, a, ty]]; solve [a, b, tx, ty] by LSQ.
    rows = []
    rhs = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([x, -y, 1.0, 0.0])
        rhs.append(u)
        rows.append([y, x, 0.0, 1.0])
        rhs.append(v)
    sol, *_ = np.linalg.lstsq(np.asarray(rows), np.asarray(rhs), rcond=None)
    a, b, tx, ty = sol
    return np.array([[a, -b, tx], [b, a, ty]], dtype=np.float64)


def apply_affine(matrix: Any, point: Any) -> tuple[float, float]:
    m = _validate_matrix(matrix)
    x, y = float(point[0]), float(point[1])
    return (
        float(m[0, 0] * x + m[0, 1] * y + m[0, 2]),
        float(m[1, 0] * x + m[1, 1] * y + m[1, 2]),
    )


def _validate_matrix(matrix: Any) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float64)
    if values.shape != (2, 3):
        raise CalibrationError(f"affine matrix must be (2, 3); got {values.shape}")
    if not np.all(np.isfinite(values)):
        raise CalibrationError("affine matrix must contain only finite values")
    return values


def save_calibration(matrix: Any, path: str | Path | None = None) -> Path:
    out = calibration_path(path)
    m = _validate_matrix(matrix)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"affine": m.tolist()}, indent=2), encoding="utf-8")
    return out


def load_calibration(path: str | Path | None = None) -> np.ndarray:
    src = calibration_path(path)
    if not src.is_file():
        raise CalibrationError(f"calibration file does not exist: {src}")
    try:
        raw = json.loads(src.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CalibrationError(f"calibration file is not valid JSON: {src}") from exc
    matrix = raw.get("affine") if isinstance(raw, dict) else raw
    return _validate_matrix(matrix)


__all__ = [
    "CalibrationError",
    "apply_affine",
    "calibration_path",
    "compute_affine",
    "load_calibration",
    "save_calibration",
]
```

Note: if the existing `calibration.py` contains `run_calibration`/`_screen_targets`
and other interactive helpers you want to retain for Plan 3, preserve them but
change their internal `compute_perspective_transform(...)` call to
`compute_affine(...)` and their saved shape to 2×3. The interactive flow is
otherwise exercised in Plan 3.

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/test_calibration.py -q`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add handos/calibration.py tests/test_calibration.py
git commit -m "feat: switch calibration to partial affine transform"
```

---

## Task 8: CursorTracker — Kalman → affine → deadzone → HID

**Files:**
- Rewrite: `handos/cursor.py`
- Test: `tests/test_cursor.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_cursor.py`:

```python
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from handos.cursor import CursorTracker
from handos.hid.macos import MacOSHID


@dataclass
class _LM:
    x: float
    y: float
    z: float = 0.0


def _hand(index_xy):
    pts = [_LM(0.5, 0.5) for _ in range(21)]
    pts[8] = _LM(index_xy[0], index_xy[1])
    return pts


def _identity_affine(w, h):
    return np.array([[w, 0.0, 0.0], [0.0, h, 0.0]])


def test_cursor_emits_move_after_warmup():
    hid = MacOSHID(dry_run=True)
    tracker = CursorTracker(
        hid, _identity_affine(1000, 800), screen_size=(1000, 800),
        deadzone_px=1.0, measurement_noise=0.0001,
    )
    for i in range(15):
        tracker.update(_hand((0.2 + 0.02 * i, 0.5)), dt=1 / 30)
    moves = [e for e in hid.events if e[0] == "move"]
    assert moves, "expected at least one move event"
    # x roughly tracks 0.2..0.48 * 1000 by the end.
    assert 200 <= moves[-1][1] <= 520


def test_cursor_deadzone_suppresses_microjitter():
    hid = MacOSHID(dry_run=True)
    tracker = CursorTracker(
        hid, _identity_affine(1000, 800), screen_size=(1000, 800),
        deadzone_px=50.0, measurement_noise=0.0001,
    )
    # Tiny movements (< deadzone in px) after the first lock should not move.
    tracker.update(_hand((0.5, 0.5)), dt=1 / 30)
    before = len([e for e in hid.events if e[0] == "move"])
    for _ in range(10):
        tracker.update(_hand((0.5001, 0.5001)), dt=1 / 30)
    after = len([e for e in hid.events if e[0] == "move"])
    assert after == before


def test_cursor_inactive_does_not_move():
    hid = MacOSHID(dry_run=True)
    tracker = CursorTracker(
        hid, _identity_affine(1000, 800), screen_size=(1000, 800),
    )
    tracker.set_active(False)
    tracker.update(_hand((0.3, 0.6)), dt=1 / 30)
    assert not [e for e in hid.events if e[0] == "move"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_cursor.py -q`
Expected: FAIL — import or attribute error for the new `CursorTracker` signature

- [ ] **Step 3: Write minimal implementation**

Replace the contents of `handos/cursor.py` with:

```python
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .calibration import apply_affine
from .constants import (
    DEFAULT_CURSOR_LANDMARK,
    DEFAULT_DEADZONE_PX,
    DEFAULT_MEASUREMENT_NOISE,
    DEFAULT_PROCESS_NOISE,
    DEFAULT_SCREEN_SIZE,
    DEFAULT_VELOCITY_THRESHOLD,
)
from .kalman import AdaptiveKalman


class CursorTracker:
    """Map a fingertip landmark to absolute, calibrated HID cursor movement."""

    def __init__(
        self,
        hid: Any,
        matrix: Any | None = None,
        *,
        screen_size: tuple[int, int] | None = None,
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
        self.active = True
        self._kalman = AdaptiveKalman(
            velocity_threshold=velocity_threshold,
            process_noise=process_noise,
            measurement_noise=measurement_noise,
        )
        self._last_screen: tuple[float, float] | None = None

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
        vt = self._kalman.threshold
        self._kalman = AdaptiveKalman(
            velocity_threshold=vt,
            process_noise=self._kalman.cv.q,
            measurement_noise=self._kalman.cv.r,
        )

    def update(
        self, landmarks: Any, dt: float, *, dragging: bool = False
    ) -> tuple[float, float] | None:
        if not self.active:
            return None
        point = landmarks[self.cursor_landmark]
        mx = float(point.x if hasattr(point, "x") else point[0])
        my = float(point.y if hasattr(point, "y") else point[1])
        smoothed = self._kalman.update((mx, my), dt)
        screen = self._to_screen(smoothed)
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
        # Never command the cursor off-display. estimateAffinePartial2D is a
        # similarity transform (uniform scale), so an aspect-mismatched
        # calibration can push the mapped point past an edge; clamp it.
        return (min(max(sx, 0.0), float(w)), min(max(sy, 0.0), float(h)))


__all__ = ["CursorTracker"]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/test_cursor.py -q`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add handos/cursor.py tests/test_cursor.py
git commit -m "feat: add absolute calibrated cursor tracker"
```

---

## Task 9: Signal-core integration smoke test

**Files:**
- Test: `tests/test_signal_core.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_signal_core.py`:

```python
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from handos.calibration import compute_affine
from handos.cursor import CursorTracker
from handos.hid.macos import MacOSHID, ScrollMomentum


@dataclass
class _LM:
    x: float
    y: float
    z: float = 0.0


def _hand(ix, iy):
    pts = [_LM(0.5, 0.5) for _ in range(21)]
    pts[8] = _LM(ix, iy)
    return pts


def test_calibrated_drag_path_moves_cursor_across_screen():
    cam = [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)]
    screen = [(0, 0), (1440, 0), (1440, 900), (0, 900)]
    matrix = compute_affine(cam, screen)
    hid = MacOSHID(dry_run=True)
    tracker = CursorTracker(
        hid, matrix, screen_size=(1440, 900),
        deadzone_px=1.0, measurement_noise=0.0001,
    )
    for i in range(30):
        f = i / 29.0
        tracker.update(_hand(0.1 + 0.8 * f, 0.1 + 0.8 * f), dt=1 / 30)
    moves = [e for e in hid.events if e[0] == "move"]
    assert moves[-1][1] > moves[0][1]  # moved right
    assert moves[-1][2] > moves[0][2]  # moved down
    assert moves[-1][1] <= 1440 + 5 and moves[-1][2] <= 900 + 5


def test_momentum_emits_then_settles():
    hid = MacOSHID(dry_run=True)
    m = ScrollMomentum(hid, decay=0.85, min_speed=0.5, duration_s=0.4)
    m.start(0.0, 30.0)
    ticks = 0
    while m.active and ticks < 100:
        m.tick(1 / 30)
        ticks += 1
    scrolls = [e for e in hid.events if e[0] == "scroll"]
    assert len(scrolls) >= 3
    assert abs(scrolls[-1][2]) < abs(scrolls[0][2])  # decayed
```

- [ ] **Step 2: Run test to verify it passes**

Run: `python3 -m pytest tests/test_signal_core.py -q`
Expected: PASS (2 tests). If it fails, the bug is in cross-module wiring — fix
the implementation, not the test.

- [ ] **Step 3: Run the full Plan 1 suite**

Run: `python3 -m pytest tests/test_kalman.py tests/test_hid.py tests/test_calibration.py tests/test_cursor.py tests/test_signal_core.py -q`
Expected: PASS (all Plan 1 tests, ~24)

- [ ] **Step 4: Commit**

```bash
git add tests/test_signal_core.py
git commit -m "test: add signal-core integration smoke test"
```

---

## Done criteria (Plan 1)

- [ ] `KalmanCV`, `KalmanCA`, `AdaptiveKalman` implemented from scratch in NumPy; CA beats CV on acceleration; selector migrates state without resetting position.
- [ ] `MacOSHID` emits CGEvent mouse move/click and pixel-unit scroll; fully exercised headless via `dry_run`.
- [ ] `ScrollMomentum` decay is dt-normalized (equal total scroll at 30 vs 60fps).
- [ ] Calibration uses `estimateAffinePartial2D`, round-trips through `~/.handos/calibration.json` as a 2×3 matrix.
- [ ] `CursorTracker` produces absolute, calibrated moves with a pixel deadzone.
- [ ] All Plan 1 test files green.

## Post-review refinements (applied during execution)

The Task 2/3 snippets above show a teaching-clear predict/update. The shipped
`handos/kalman.py` factors the step into shared module helpers
`_validate_step` (rejects `dt<=0`/NaN and non-finite measurements) and
`_predict_update` (uses `np.linalg.solve` instead of `inv`, the **Joseph-form**
covariance update, and a `MIN_MEASUREMENT_VARIANCE = 1e-9` floor so `R` stays
positive-definite at zero measurement noise). Both `KalmanCV` and `KalmanCA`
call these. This restores the numerical guarantees the original
`FingertipKalman` had and is covered by added tests (dt guard, zero-noise
stability, CA→CV migration continuity). `CursorTracker._to_screen` clamps to
display bounds (see Task 8 snippet).

## Hands-off / later plans

- Live CGEvent injection (requires Accessibility permission) and real display
  bounds are validated on-device in Plan 3.
- `MacOSHID.move` while a button is held should pass `dragging=True`; the
  drag-state wiring lives in the dispatcher (Plan 2) and loop (Plan 3).
- Legacy `FingertipKalman`, `VirtualHIDDevice` (IOKit), and their tests are
  removed in Plan 3 cleanup; until then, run the Plan 1 test files explicitly.
```
