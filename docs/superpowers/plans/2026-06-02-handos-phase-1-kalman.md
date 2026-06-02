# HandOS Phase 1 Kalman Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify the HandOS Phase 1 Python scaffold, Kalman fingertip predictor, and benchmark artifact.

**Architecture:** Keep Phase 1 isolated to the signal-processing layer. `handos/kalman.py` owns the stateful four-state Kalman filter, while `kalman_benchmark.py` owns synthetic replay, metrics, file loading, and plotting. Tests exercise the public API and benchmark helpers without camera, HID, MediaPipe, OpenCV, or macOS permissions.

**Tech Stack:** Python 3.11+, NumPy, matplotlib, pytest, setuptools.

---

## Scope Check

This plan implements only the approved Phase 1 spec at `docs/superpowers/specs/2026-06-02-handos-phase-1-kalman-design.md`.

In scope:

- Python package scaffold
- `FingertipKalman`
- deterministic Kalman tests
- benchmark script with synthetic data, metrics, JSON/CSV input, and plotting

Out of scope for this phase:

- virtual HID
- MediaPipe camera pipeline
- cursor mapping
- calibration
- gesture runtime
- HUD overlay

## File Structure

- Create `pyproject.toml`: package metadata, runtime dependencies for this phase, pytest dev extra.
- Create `handos/__init__.py`: package version and public export for `FingertipKalman`.
- Create `handos/kalman.py`: four-state Kalman filter with validation, timestamp-based `dt`, one-frame prediction, dead zone, adaptive measurement noise, and diagnostic read-only properties used by tests and benchmark.
- Create `tests/test_kalman.py`: unit tests for filter API behavior.
- Create `tests/test_kalman_benchmark.py`: unit tests for benchmark helper functions and data loading.
- Create `kalman_benchmark.py`: deterministic synthetic replay, EMA comparison, Kalman comparison, RMS metrics, file loaders, and matplotlib CLI.

## Task 1: Project Scaffold And Constructor Validation

**Files:**
- Create: `pyproject.toml`
- Create: `handos/__init__.py`
- Create: `handos/kalman.py`
- Create: `tests/test_kalman.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_kalman.py` with this content:

```python
import math

import pytest

from handos.kalman import FingertipKalman


@pytest.mark.parametrize(
    ("process_noise", "measurement_noise", "dt", "dead_zone_threshold", "message"),
    [
        (-0.01, 0.1, 1 / 30, 0.002, "process_noise"),
        (0.01, -0.1, 1 / 30, 0.002, "measurement_noise"),
        (0.01, 0.1, 0.0, 0.002, "dt"),
        (0.01, 0.1, math.inf, 0.002, "dt"),
        (0.01, 0.1, 1 / 30, -0.001, "dead_zone_threshold"),
    ],
)
def test_constructor_rejects_invalid_config(
    process_noise,
    measurement_noise,
    dt,
    dead_zone_threshold,
    message,
):
    with pytest.raises(ValueError, match=message):
        FingertipKalman(
            process_noise=process_noise,
            measurement_noise=measurement_noise,
            dt=dt,
            dead_zone_threshold=dead_zone_threshold,
        )


@pytest.mark.parametrize(("x", "y"), [(math.nan, 0.5), (0.5, math.inf)])
def test_update_rejects_non_finite_measurements(x, y):
    kalman = FingertipKalman(process_noise=0.01, measurement_noise=0.1, dt=1 / 30)

    with pytest.raises(ValueError, match="measurement"):
        kalman.update(x, y, timestamp=1.0)


def test_reset_returns_filter_to_uninitialized_state():
    kalman = FingertipKalman(process_noise=0.01, measurement_noise=0.1, dt=1 / 30)

    assert not kalman.initialized
    assert kalman.predict() == pytest.approx((0.0, 0.0))

    kalman.update(0.4, 0.6, timestamp=10.0)
    assert kalman.initialized

    kalman.reset()

    assert not kalman.initialized
    assert kalman.current_dt == pytest.approx(1 / 30)
    assert kalman.measurement_noise_scale == pytest.approx(1.0)
    assert kalman.predict() == pytest.approx((0.0, 0.0))
```

- [ ] **Step 2: Run the tests to verify they fail**

Run:

```bash
python -m pytest tests/test_kalman.py -v
```

Expected: FAIL during collection with `ModuleNotFoundError: No module named 'handos'`.

- [ ] **Step 3: Create the minimal scaffold and validation implementation**

Create `pyproject.toml` with this content:

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "handos"
version = "0.1.0"
description = "Hand-gesture laptop controller"
requires-python = ">=3.11"
dependencies = [
    "numpy>=1.24",
    "matplotlib>=3.7",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]
```

Create `handos/__init__.py` with this content:

```python
from .kalman import FingertipKalman

__all__ = ["FingertipKalman"]
__version__ = "0.1.0"
```

Create `handos/kalman.py` with this content:

```python
from __future__ import annotations

import math


class FingertipKalman:
    """Four-state fingertip Kalman filter for normalized camera coordinates."""

    def __init__(
        self,
        process_noise: float,
        measurement_noise: float,
        dt: float,
        *,
        dead_zone_threshold: float = 0.002,
    ) -> None:
        self.process_noise = self._validate_non_negative("process_noise", process_noise)
        self.measurement_noise = self._validate_non_negative(
            "measurement_noise",
            measurement_noise,
        )
        self.default_dt = self._validate_positive("dt", dt)
        self.dead_zone_threshold = self._validate_non_negative(
            "dead_zone_threshold",
            dead_zone_threshold,
        )
        self.reset()

    @property
    def initialized(self) -> bool:
        return self._state is not None

    @property
    def current_dt(self) -> float:
        return self._current_dt

    @property
    def measurement_noise_scale(self) -> float:
        return self._measurement_noise_scale

    @property
    def velocity(self) -> tuple[float, float]:
        if self._state is None:
            return (0.0, 0.0)
        return (self._state[2], self._state[3])

    def update(self, x: float, y: float, timestamp: float) -> tuple[float, float]:
        measurement_x = self._validate_finite("measurement x", x)
        measurement_y = self._validate_finite("measurement y", y)
        self._validate_finite("timestamp", timestamp)

        if self._state is None:
            self._state = [measurement_x, measurement_y, 0.0, 0.0]
            self._last_timestamp = timestamp
            return self.predict()

        if timestamp <= self._last_timestamp:
            raise ValueError("timestamp must increase monotonically")

        self._current_dt = timestamp - self._last_timestamp
        self._last_timestamp = timestamp
        self._state[0] = measurement_x
        self._state[1] = measurement_y
        return self.predict()

    def predict(self) -> tuple[float, float]:
        if self._state is None:
            return (0.0, 0.0)
        return (self._clip01(self._state[0]), self._clip01(self._state[1]))

    def reset(self) -> None:
        self._state: list[float] | None = None
        self._last_timestamp: float | None = None
        self._current_dt = self.default_dt
        self._measurement_noise_scale = 1.0

    @staticmethod
    def _validate_finite(name: str, value: float) -> float:
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"{name} must be finite")
        return numeric

    @classmethod
    def _validate_non_negative(cls, name: str, value: float) -> float:
        numeric = cls._validate_finite(name, value)
        if numeric < 0:
            raise ValueError(f"{name} must be non-negative")
        return numeric

    @classmethod
    def _validate_positive(cls, name: str, value: float) -> float:
        numeric = cls._validate_finite(name, value)
        if numeric <= 0:
            raise ValueError(f"{name} must be positive")
        return numeric

    @staticmethod
    def _clip01(value: float) -> float:
        return min(1.0, max(0.0, value))
```

- [ ] **Step 4: Run the tests to verify they pass**

Run:

```bash
python -m pytest tests/test_kalman.py -v
```

Expected: PASS for the three tests in `tests/test_kalman.py`.

- [ ] **Step 5: Commit**

Run:

```bash
git add pyproject.toml handos/__init__.py handos/kalman.py tests/test_kalman.py
git commit -m "feat: scaffold kalman package"
```

Expected: commit succeeds.

## Task 2: Kalman Update, Convergence, And Real Timestamp Delta

**Files:**
- Modify: `tests/test_kalman.py`
- Modify: `handos/kalman.py`

- [ ] **Step 1: Add failing tests for convergence and real `dt`**

Append these tests to `tests/test_kalman.py`:

```python

def test_repeated_measurements_converge_to_observed_position():
    kalman = FingertipKalman(
        process_noise=0.01,
        measurement_noise=0.05,
        dt=1 / 30,
        dead_zone_threshold=0.0,
    )

    estimate = (0.0, 0.0)
    for frame in range(1, 45):
        estimate = kalman.update(0.72, 0.24, timestamp=frame / 30)

    assert estimate == pytest.approx((0.72, 0.24), abs=0.015)


def test_update_uses_real_timestamp_delta():
    kalman = FingertipKalman(process_noise=0.01, measurement_noise=0.1, dt=1 / 30)

    kalman.update(0.2, 0.3, timestamp=10.0)
    kalman.update(0.3, 0.4, timestamp=10.125)

    assert kalman.current_dt == pytest.approx(0.125)


def test_non_monotonic_timestamp_is_rejected():
    kalman = FingertipKalman(process_noise=0.01, measurement_noise=0.1, dt=1 / 30)
    kalman.update(0.2, 0.3, timestamp=10.0)

    with pytest.raises(ValueError, match="timestamp"):
        kalman.update(0.3, 0.4, timestamp=10.0)


def test_filter_does_not_snap_directly_to_noisy_measurement():
    kalman = FingertipKalman(
        process_noise=0.01,
        measurement_noise=0.5,
        dt=1 / 30,
        dead_zone_threshold=0.0,
    )

    kalman.update(0.50, 0.50, timestamp=0.0)
    estimate = kalman.update(0.80, 0.50, timestamp=1 / 30)

    assert 0.50 < estimate[0] < 0.80
    assert estimate[1] == pytest.approx(0.50)
```

- [ ] **Step 2: Run the tests to verify the new behavior fails**

Run:

```bash
python -m pytest tests/test_kalman.py -v
```

Expected: FAIL because the current implementation overwrites position directly and returns `0.80` for the noisy x measurement.

- [ ] **Step 3: Replace `handos/kalman.py` with the covariance-backed filter**

Replace `handos/kalman.py` with this content:

```python
from __future__ import annotations

import math

import numpy as np


class FingertipKalman:
    """Four-state fingertip Kalman filter for normalized camera coordinates."""

    def __init__(
        self,
        process_noise: float,
        measurement_noise: float,
        dt: float,
        *,
        dead_zone_threshold: float = 0.002,
    ) -> None:
        self.process_noise = self._validate_non_negative("process_noise", process_noise)
        self.measurement_noise = self._validate_non_negative(
            "measurement_noise",
            measurement_noise,
        )
        self.default_dt = self._validate_positive("dt", dt)
        self.dead_zone_threshold = self._validate_non_negative(
            "dead_zone_threshold",
            dead_zone_threshold,
        )
        self._observation_matrix = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=float,
        )
        self._identity = np.eye(4, dtype=float)
        self.reset()

    @property
    def initialized(self) -> bool:
        return self._state is not None

    @property
    def current_dt(self) -> float:
        return self._current_dt

    @property
    def measurement_noise_scale(self) -> float:
        return self._measurement_noise_scale

    @property
    def velocity(self) -> tuple[float, float]:
        if self._state is None:
            return (0.0, 0.0)
        return (float(self._state[2]), float(self._state[3]))

    def update(self, x: float, y: float, timestamp: float) -> tuple[float, float]:
        measurement = np.array(
            [
                self._validate_finite("measurement x", x),
                self._validate_finite("measurement y", y),
            ],
            dtype=float,
        )
        timestamp = self._validate_finite("timestamp", timestamp)

        if self._state is None:
            self._state = np.array(
                [measurement[0], measurement[1], 0.0, 0.0],
                dtype=float,
            )
            self._covariance = np.eye(4, dtype=float)
            self._last_timestamp = timestamp
            return self.predict()

        if timestamp <= self._last_timestamp:
            raise ValueError("timestamp must increase monotonically")

        self._current_dt = timestamp - self._last_timestamp
        self._last_timestamp = timestamp

        transition = self._transition_matrix(self._current_dt)
        predicted_state = transition @ self._state
        predicted_covariance = (
            transition @ self._covariance @ transition.T
            + self._process_noise_covariance(self._current_dt)
        )

        innovation = measurement - self._observation_matrix @ predicted_state
        self._last_innovation_norm = float(np.linalg.norm(innovation))
        self._measurement_noise_scale = 1.0
        measurement_covariance = self._measurement_noise_covariance()

        innovation_covariance = (
            self._observation_matrix
            @ predicted_covariance
            @ self._observation_matrix.T
            + measurement_covariance
        )
        kalman_gain = (
            predicted_covariance
            @ self._observation_matrix.T
            @ np.linalg.inv(innovation_covariance)
        )

        self._state = predicted_state + kalman_gain @ innovation
        self._covariance = (
            self._identity - kalman_gain @ self._observation_matrix
        ) @ predicted_covariance

        return self.predict()

    def predict(self) -> tuple[float, float]:
        if self._state is None:
            return (0.0, 0.0)

        transition = self._transition_matrix(self._current_dt)
        predicted = transition @ self._state
        return (self._clip01(float(predicted[0])), self._clip01(float(predicted[1])))

    def reset(self) -> None:
        self._state: np.ndarray | None = None
        self._covariance = np.eye(4, dtype=float)
        self._last_timestamp: float | None = None
        self._current_dt = self.default_dt
        self._measurement_noise_scale = 1.0
        self._last_innovation_norm = 0.0

    def _transition_matrix(self, dt: float) -> np.ndarray:
        return np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )

    def _process_noise_covariance(self, dt: float) -> np.ndarray:
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        return self.process_noise * np.array(
            [
                [dt4 / 4.0, 0.0, dt3 / 2.0, 0.0],
                [0.0, dt4 / 4.0, 0.0, dt3 / 2.0],
                [dt3 / 2.0, 0.0, dt2, 0.0],
                [0.0, dt3 / 2.0, 0.0, dt2],
            ],
            dtype=float,
        )

    def _measurement_noise_covariance(self) -> np.ndarray:
        variance = self.measurement_noise * self._measurement_noise_scale
        return np.eye(2, dtype=float) * variance

    @staticmethod
    def _validate_finite(name: str, value: float) -> float:
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"{name} must be finite")
        return numeric

    @classmethod
    def _validate_non_negative(cls, name: str, value: float) -> float:
        numeric = cls._validate_finite(name, value)
        if numeric < 0:
            raise ValueError(f"{name} must be non-negative")
        return numeric

    @classmethod
    def _validate_positive(cls, name: str, value: float) -> float:
        numeric = cls._validate_finite(name, value)
        if numeric <= 0:
            raise ValueError(f"{name} must be positive")
        return numeric

    @staticmethod
    def _clip01(value: float) -> float:
        return min(1.0, max(0.0, value))
```

- [ ] **Step 4: Run the tests to verify they pass**

Run:

```bash
python -m pytest tests/test_kalman.py -v
```

Expected: PASS for all tests in `tests/test_kalman.py`.

- [ ] **Step 5: Commit**

Run:

```bash
git add handos/kalman.py tests/test_kalman.py
git commit -m "feat: add kalman update model"
```

Expected: commit succeeds.

## Task 3: One-Frame Prediction And Velocity Dead Zone

**Files:**
- Modify: `tests/test_kalman.py`
- Modify: `handos/kalman.py`

- [ ] **Step 1: Add failing tests for prediction and dead-zone locking**

Append these tests to `tests/test_kalman.py`:

```python

def test_update_returns_one_frame_prediction():
    kalman = FingertipKalman(
        process_noise=0.05,
        measurement_noise=0.01,
        dt=0.1,
        dead_zone_threshold=0.0,
    )

    kalman.update(0.10, 0.50, timestamp=0.0)
    kalman.update(0.20, 0.50, timestamp=0.1)
    kalman.update(0.30, 0.50, timestamp=0.2)
    predicted = kalman.update(0.40, 0.50, timestamp=0.3)

    assert predicted[0] > 0.40
    assert predicted[1] == pytest.approx(0.50, abs=0.03)
    assert kalman.predict() == pytest.approx(predicted)


def test_dead_zone_zeroes_small_velocity_and_locks_prediction():
    kalman = FingertipKalman(
        process_noise=0.01,
        measurement_noise=0.1,
        dt=0.1,
        dead_zone_threshold=10.0,
    )

    kalman.update(0.50, 0.50, timestamp=0.0)
    predicted = kalman.update(0.501, 0.5005, timestamp=0.1)

    assert kalman.velocity == pytest.approx((0.0, 0.0))
    assert kalman.predict() == pytest.approx(predicted)
```

- [ ] **Step 2: Run the tests to verify the new behavior fails**

Run:

```bash
python -m pytest tests/test_kalman.py::test_update_returns_one_frame_prediction tests/test_kalman.py::test_dead_zone_zeroes_small_velocity_and_locks_prediction -v
```

Expected: FAIL because the filter does not zero velocity under the dead-zone threshold.

- [ ] **Step 3: Add dead-zone application to the filter**

Replace `handos/kalman.py` with this content:

```python
from __future__ import annotations

import math

import numpy as np


class FingertipKalman:
    """Four-state fingertip Kalman filter for normalized camera coordinates."""

    def __init__(
        self,
        process_noise: float,
        measurement_noise: float,
        dt: float,
        *,
        dead_zone_threshold: float = 0.002,
    ) -> None:
        self.process_noise = self._validate_non_negative("process_noise", process_noise)
        self.measurement_noise = self._validate_non_negative(
            "measurement_noise",
            measurement_noise,
        )
        self.default_dt = self._validate_positive("dt", dt)
        self.dead_zone_threshold = self._validate_non_negative(
            "dead_zone_threshold",
            dead_zone_threshold,
        )
        self._observation_matrix = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=float,
        )
        self._identity = np.eye(4, dtype=float)
        self.reset()

    @property
    def initialized(self) -> bool:
        return self._state is not None

    @property
    def current_dt(self) -> float:
        return self._current_dt

    @property
    def measurement_noise_scale(self) -> float:
        return self._measurement_noise_scale

    @property
    def velocity(self) -> tuple[float, float]:
        if self._state is None:
            return (0.0, 0.0)
        return (float(self._state[2]), float(self._state[3]))

    def update(self, x: float, y: float, timestamp: float) -> tuple[float, float]:
        measurement = np.array(
            [
                self._validate_finite("measurement x", x),
                self._validate_finite("measurement y", y),
            ],
            dtype=float,
        )
        timestamp = self._validate_finite("timestamp", timestamp)

        if self._state is None:
            self._state = np.array(
                [measurement[0], measurement[1], 0.0, 0.0],
                dtype=float,
            )
            self._covariance = np.eye(4, dtype=float)
            self._last_timestamp = timestamp
            return self.predict()

        if timestamp <= self._last_timestamp:
            raise ValueError("timestamp must increase monotonically")

        self._current_dt = timestamp - self._last_timestamp
        self._last_timestamp = timestamp

        transition = self._transition_matrix(self._current_dt)
        predicted_state = transition @ self._state
        predicted_covariance = (
            transition @ self._covariance @ transition.T
            + self._process_noise_covariance(self._current_dt)
        )

        innovation = measurement - self._observation_matrix @ predicted_state
        self._last_innovation_norm = float(np.linalg.norm(innovation))
        self._measurement_noise_scale = 1.0
        measurement_covariance = self._measurement_noise_covariance()

        innovation_covariance = (
            self._observation_matrix
            @ predicted_covariance
            @ self._observation_matrix.T
            + measurement_covariance
        )
        kalman_gain = (
            predicted_covariance
            @ self._observation_matrix.T
            @ np.linalg.inv(innovation_covariance)
        )

        self._state = predicted_state + kalman_gain @ innovation
        self._covariance = (
            self._identity - kalman_gain @ self._observation_matrix
        ) @ predicted_covariance
        self._apply_dead_zone()

        return self.predict()

    def predict(self) -> tuple[float, float]:
        if self._state is None:
            return (0.0, 0.0)

        transition = self._transition_matrix(self._current_dt)
        predicted = transition @ self._state
        return (self._clip01(float(predicted[0])), self._clip01(float(predicted[1])))

    def reset(self) -> None:
        self._state: np.ndarray | None = None
        self._covariance = np.eye(4, dtype=float)
        self._last_timestamp: float | None = None
        self._current_dt = self.default_dt
        self._measurement_noise_scale = 1.0
        self._last_innovation_norm = 0.0

    def _apply_dead_zone(self) -> None:
        if self._state is None:
            return
        speed = math.hypot(float(self._state[2]), float(self._state[3]))
        if speed < self.dead_zone_threshold:
            self._state[2] = 0.0
            self._state[3] = 0.0

    def _transition_matrix(self, dt: float) -> np.ndarray:
        return np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )

    def _process_noise_covariance(self, dt: float) -> np.ndarray:
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        return self.process_noise * np.array(
            [
                [dt4 / 4.0, 0.0, dt3 / 2.0, 0.0],
                [0.0, dt4 / 4.0, 0.0, dt3 / 2.0],
                [dt3 / 2.0, 0.0, dt2, 0.0],
                [0.0, dt3 / 2.0, 0.0, dt2],
            ],
            dtype=float,
        )

    def _measurement_noise_covariance(self) -> np.ndarray:
        variance = self.measurement_noise * self._measurement_noise_scale
        return np.eye(2, dtype=float) * variance

    @staticmethod
    def _validate_finite(name: str, value: float) -> float:
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"{name} must be finite")
        return numeric

    @classmethod
    def _validate_non_negative(cls, name: str, value: float) -> float:
        numeric = cls._validate_finite(name, value)
        if numeric < 0:
            raise ValueError(f"{name} must be non-negative")
        return numeric

    @classmethod
    def _validate_positive(cls, name: str, value: float) -> float:
        numeric = cls._validate_finite(name, value)
        if numeric <= 0:
            raise ValueError(f"{name} must be positive")
        return numeric

    @staticmethod
    def _clip01(value: float) -> float:
        return min(1.0, max(0.0, value))
```

- [ ] **Step 4: Run the tests to verify they pass**

Run:

```bash
python -m pytest tests/test_kalman.py -v
```

Expected: PASS for all tests in `tests/test_kalman.py`.

- [ ] **Step 5: Commit**

Run:

```bash
git add handos/kalman.py tests/test_kalman.py
git commit -m "feat: add kalman prediction dead zone"
```

Expected: commit succeeds.

## Task 4: Adaptive Measurement Noise

**Files:**
- Modify: `tests/test_kalman.py`
- Modify: `handos/kalman.py`

- [ ] **Step 1: Add a failing test for adaptive measurement noise**

Append this test to `tests/test_kalman.py`:

```python

def test_adaptive_measurement_noise_changes_with_innovation_size():
    kalman = FingertipKalman(
        process_noise=0.01,
        measurement_noise=0.1,
        dt=1 / 30,
        dead_zone_threshold=0.0,
    )

    kalman.update(0.50, 0.50, timestamp=0.0)
    kalman.update(0.502, 0.501, timestamp=1 / 30)
    small_innovation_scale = kalman.measurement_noise_scale

    kalman.update(0.90, 0.10, timestamp=2 / 30)
    large_innovation_scale = kalman.measurement_noise_scale

    assert small_innovation_scale < 1.0
    assert large_innovation_scale > 1.0
    assert large_innovation_scale > small_innovation_scale
```

- [ ] **Step 2: Run the test to verify it fails**

Run:

```bash
python -m pytest tests/test_kalman.py::test_adaptive_measurement_noise_changes_with_innovation_size -v
```

Expected: FAIL because `measurement_noise_scale` remains `1.0`.

- [ ] **Step 3: Implement adaptive measurement-noise scaling**

Replace `handos/kalman.py` with this content:

```python
from __future__ import annotations

import math

import numpy as np

LOW_INNOVATION_THRESHOLD = 0.01
HIGH_INNOVATION_THRESHOLD = 0.08
MIN_MEASUREMENT_NOISE_SCALE = 0.5
MAX_MEASUREMENT_NOISE_SCALE = 8.0


class FingertipKalman:
    """Four-state fingertip Kalman filter for normalized camera coordinates."""

    def __init__(
        self,
        process_noise: float,
        measurement_noise: float,
        dt: float,
        *,
        dead_zone_threshold: float = 0.002,
    ) -> None:
        self.process_noise = self._validate_non_negative("process_noise", process_noise)
        self.measurement_noise = self._validate_non_negative(
            "measurement_noise",
            measurement_noise,
        )
        self.default_dt = self._validate_positive("dt", dt)
        self.dead_zone_threshold = self._validate_non_negative(
            "dead_zone_threshold",
            dead_zone_threshold,
        )
        self._observation_matrix = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=float,
        )
        self._identity = np.eye(4, dtype=float)
        self.reset()

    @property
    def initialized(self) -> bool:
        return self._state is not None

    @property
    def current_dt(self) -> float:
        return self._current_dt

    @property
    def measurement_noise_scale(self) -> float:
        return self._measurement_noise_scale

    @property
    def velocity(self) -> tuple[float, float]:
        if self._state is None:
            return (0.0, 0.0)
        return (float(self._state[2]), float(self._state[3]))

    def update(self, x: float, y: float, timestamp: float) -> tuple[float, float]:
        measurement = np.array(
            [
                self._validate_finite("measurement x", x),
                self._validate_finite("measurement y", y),
            ],
            dtype=float,
        )
        timestamp = self._validate_finite("timestamp", timestamp)

        if self._state is None:
            self._state = np.array(
                [measurement[0], measurement[1], 0.0, 0.0],
                dtype=float,
            )
            self._covariance = np.eye(4, dtype=float)
            self._last_timestamp = timestamp
            return self.predict()

        if timestamp <= self._last_timestamp:
            raise ValueError("timestamp must increase monotonically")

        self._current_dt = timestamp - self._last_timestamp
        self._last_timestamp = timestamp

        transition = self._transition_matrix(self._current_dt)
        predicted_state = transition @ self._state
        predicted_covariance = (
            transition @ self._covariance @ transition.T
            + self._process_noise_covariance(self._current_dt)
        )

        innovation = measurement - self._observation_matrix @ predicted_state
        self._last_innovation_norm = float(np.linalg.norm(innovation))
        self._measurement_noise_scale = self._adaptive_measurement_noise_scale(
            self._last_innovation_norm,
        )
        measurement_covariance = self._measurement_noise_covariance()

        innovation_covariance = (
            self._observation_matrix
            @ predicted_covariance
            @ self._observation_matrix.T
            + measurement_covariance
        )
        kalman_gain = (
            predicted_covariance
            @ self._observation_matrix.T
            @ np.linalg.inv(innovation_covariance)
        )

        self._state = predicted_state + kalman_gain @ innovation
        self._covariance = (
            self._identity - kalman_gain @ self._observation_matrix
        ) @ predicted_covariance
        self._apply_dead_zone()

        return self.predict()

    def predict(self) -> tuple[float, float]:
        if self._state is None:
            return (0.0, 0.0)

        transition = self._transition_matrix(self._current_dt)
        predicted = transition @ self._state
        return (self._clip01(float(predicted[0])), self._clip01(float(predicted[1])))

    def reset(self) -> None:
        self._state: np.ndarray | None = None
        self._covariance = np.eye(4, dtype=float)
        self._last_timestamp: float | None = None
        self._current_dt = self.default_dt
        self._measurement_noise_scale = 1.0
        self._last_innovation_norm = 0.0

    def _apply_dead_zone(self) -> None:
        if self._state is None:
            return
        speed = math.hypot(float(self._state[2]), float(self._state[3]))
        if speed < self.dead_zone_threshold:
            self._state[2] = 0.0
            self._state[3] = 0.0

    def _transition_matrix(self, dt: float) -> np.ndarray:
        return np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )

    def _process_noise_covariance(self, dt: float) -> np.ndarray:
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        return self.process_noise * np.array(
            [
                [dt4 / 4.0, 0.0, dt3 / 2.0, 0.0],
                [0.0, dt4 / 4.0, 0.0, dt3 / 2.0],
                [dt3 / 2.0, 0.0, dt2, 0.0],
                [0.0, dt3 / 2.0, 0.0, dt2],
            ],
            dtype=float,
        )

    def _measurement_noise_covariance(self) -> np.ndarray:
        variance = self.measurement_noise * self._measurement_noise_scale
        return np.eye(2, dtype=float) * variance

    def _adaptive_measurement_noise_scale(self, innovation_norm: float) -> float:
        if innovation_norm <= LOW_INNOVATION_THRESHOLD:
            return MIN_MEASUREMENT_NOISE_SCALE
        if innovation_norm >= HIGH_INNOVATION_THRESHOLD:
            return MAX_MEASUREMENT_NOISE_SCALE

        span = HIGH_INNOVATION_THRESHOLD - LOW_INNOVATION_THRESHOLD
        ratio = (innovation_norm - LOW_INNOVATION_THRESHOLD) / span
        return MIN_MEASUREMENT_NOISE_SCALE + ratio * (
            MAX_MEASUREMENT_NOISE_SCALE - MIN_MEASUREMENT_NOISE_SCALE
        )

    @staticmethod
    def _validate_finite(name: str, value: float) -> float:
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"{name} must be finite")
        return numeric

    @classmethod
    def _validate_non_negative(cls, name: str, value: float) -> float:
        numeric = cls._validate_finite(name, value)
        if numeric < 0:
            raise ValueError(f"{name} must be non-negative")
        return numeric

    @classmethod
    def _validate_positive(cls, name: str, value: float) -> float:
        numeric = cls._validate_finite(name, value)
        if numeric <= 0:
            raise ValueError(f"{name} must be positive")
        return numeric

    @staticmethod
    def _clip01(value: float) -> float:
        return min(1.0, max(0.0, value))
```

- [ ] **Step 4: Run the tests to verify they pass**

Run:

```bash
python -m pytest tests/test_kalman.py -v
```

Expected: PASS for all tests in `tests/test_kalman.py`.

- [ ] **Step 5: Commit**

Run:

```bash
git add handos/kalman.py tests/test_kalman.py
git commit -m "feat: add adaptive kalman measurement noise"
```

Expected: commit succeeds.

## Task 5: Synthetic Benchmark, EMA Comparison, And Metrics

**Files:**
- Create: `kalman_benchmark.py`
- Create: `tests/test_kalman_benchmark.py`

- [ ] **Step 1: Write failing benchmark tests**

Create `tests/test_kalman_benchmark.py` with this content:

```python
import math

from kalman_benchmark import (
    compute_metrics,
    generate_synthetic_sequence,
    run_filters,
)


def test_synthetic_sequence_and_filters_have_matching_shapes():
    sequence = generate_synthetic_sequence(samples=90, seed=7)
    outputs = run_filters(sequence)

    assert sequence.timestamps.shape == (90,)
    assert sequence.observed.shape == (90, 2)
    assert sequence.truth.shape == (90, 2)
    assert outputs.raw.shape == (90, 2)
    assert outputs.ema.shape == (90, 2)
    assert outputs.kalman.shape == (90, 2)


def test_kalman_reduces_still_segment_jitter_against_raw_points():
    sequence = generate_synthetic_sequence(samples=150, seed=11)
    outputs = run_filters(sequence)
    metrics = compute_metrics(sequence, outputs)

    assert metrics["raw"]["jitter_rms"] > 0
    assert metrics["kalman"]["jitter_rms"] < metrics["raw"]["jitter_rms"]
    assert math.isfinite(metrics["kalman"]["lag_rmse"])
```

- [ ] **Step 2: Run the benchmark tests to verify they fail**

Run:

```bash
python -m pytest tests/test_kalman_benchmark.py -v
```

Expected: FAIL during collection with `ModuleNotFoundError: No module named 'kalman_benchmark'`.

- [ ] **Step 3: Create the benchmark helpers**

Create `kalman_benchmark.py` with this content:

```python
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from handos.kalman import FingertipKalman


@dataclass(frozen=True)
class SequenceData:
    timestamps: np.ndarray
    observed: np.ndarray
    truth: np.ndarray | None
    still_mask: np.ndarray
    motion_mask: np.ndarray


@dataclass(frozen=True)
class FilterOutputs:
    raw: np.ndarray
    ema: np.ndarray
    kalman: np.ndarray


def generate_synthetic_sequence(samples: int = 180, seed: int = 3) -> SequenceData:
    if samples < 30:
        raise ValueError("samples must be at least 30")

    rng = np.random.default_rng(seed)
    timestamps = np.arange(samples, dtype=float) / 30.0
    truth = np.zeros((samples, 2), dtype=float)

    motion_start = samples // 3
    motion_end = (samples * 2) // 3

    start = np.array([0.25, 0.45], dtype=float)
    end = np.array([0.75, 0.55], dtype=float)
    truth[:motion_start] = start

    motion_count = max(1, motion_end - motion_start)
    for index in range(motion_start, motion_end):
        fraction = (index - motion_start) / max(1, motion_count - 1)
        truth[index] = start + fraction * (end - start)

    truth[motion_end:] = end

    still_mask = np.zeros(samples, dtype=bool)
    still_mask[:motion_start] = True
    still_mask[motion_end:] = True
    motion_mask = ~still_mask

    observed = np.clip(truth + rng.normal(0.0, 0.012, size=truth.shape), 0.0, 1.0)

    return SequenceData(
        timestamps=timestamps,
        observed=observed,
        truth=truth,
        still_mask=still_mask,
        motion_mask=motion_mask,
    )


def ema_filter(points: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    if len(points) == 0:
        raise ValueError("points must not be empty")

    filtered = np.zeros_like(points, dtype=float)
    filtered[0] = points[0]
    for index in range(1, len(points)):
        filtered[index] = alpha * points[index] + (1.0 - alpha) * filtered[index - 1]
    return filtered


def kalman_filter(points: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    if len(points) != len(timestamps):
        raise ValueError("points and timestamps must have the same length")
    if len(points) == 0:
        raise ValueError("points must not be empty")

    filter_ = FingertipKalman(
        process_noise=0.005,
        measurement_noise=0.03,
        dt=1 / 30,
        dead_zone_threshold=0.001,
    )
    output = np.zeros_like(points, dtype=float)
    for index, point in enumerate(points):
        output[index] = filter_.update(
            float(point[0]),
            float(point[1]),
            timestamp=float(timestamps[index]),
        )
    return output


def run_filters(sequence: SequenceData) -> FilterOutputs:
    return FilterOutputs(
        raw=np.array(sequence.observed, dtype=float),
        ema=ema_filter(sequence.observed),
        kalman=kalman_filter(sequence.observed, sequence.timestamps),
    )


def compute_metrics(
    sequence: SequenceData,
    outputs: FilterOutputs,
) -> dict[str, dict[str, float]]:
    if sequence.truth is None:
        return {
            "raw": {"jitter_rms": _path_smoothness(outputs.raw), "lag_rmse": float("nan")},
            "ema": {"jitter_rms": _path_smoothness(outputs.ema), "lag_rmse": float("nan")},
            "kalman": {
                "jitter_rms": _path_smoothness(outputs.kalman),
                "lag_rmse": float("nan"),
            },
        }

    return {
        "raw": {
            "jitter_rms": _rms_error(outputs.raw, sequence.truth, sequence.still_mask),
            "lag_rmse": _rms_error(outputs.raw, sequence.truth, sequence.motion_mask),
        },
        "ema": {
            "jitter_rms": _rms_error(outputs.ema, sequence.truth, sequence.still_mask),
            "lag_rmse": _rms_error(outputs.ema, sequence.truth, sequence.motion_mask),
        },
        "kalman": {
            "jitter_rms": _rms_error(outputs.kalman, sequence.truth, sequence.still_mask),
            "lag_rmse": _rms_error(outputs.kalman, sequence.truth, sequence.motion_mask),
        },
    }


def _rms_error(points: np.ndarray, reference: np.ndarray, mask: np.ndarray) -> float:
    selected = points[mask] - reference[mask]
    if len(selected) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(np.sum(selected * selected, axis=1))))


def _path_smoothness(points: np.ndarray) -> float:
    if len(points) < 2:
        return float("nan")
    deltas = np.diff(points, axis=0)
    return float(np.sqrt(np.mean(np.sum(deltas * deltas, axis=1))))
```

- [ ] **Step 4: Run the benchmark tests to verify they pass**

Run:

```bash
python -m pytest tests/test_kalman_benchmark.py -v
```

Expected: PASS for both tests in `tests/test_kalman_benchmark.py`.

- [ ] **Step 5: Run all current tests**

Run:

```bash
python -m pytest -v
```

Expected: PASS for all tests in `tests/test_kalman.py` and `tests/test_kalman_benchmark.py`.

- [ ] **Step 6: Commit**

Run:

```bash
git add kalman_benchmark.py tests/test_kalman_benchmark.py
git commit -m "feat: add kalman benchmark metrics"
```

Expected: commit succeeds.

## Task 6: Benchmark File Loading, Plotting, And CLI

**Files:**
- Modify: `kalman_benchmark.py`
- Modify: `tests/test_kalman_benchmark.py`

- [ ] **Step 1: Add failing tests for JSON and CSV input loading**

Append these tests to `tests/test_kalman_benchmark.py`:

```python

def test_load_sequence_reads_json_records(tmp_path):
    input_path = tmp_path / "sequence.json"
    input_path.write_text(
        """
[
  {"timestamp": 0.0, "x": 0.10, "y": 0.20},
  {"timestamp": 0.1, "x": 0.20, "y": 0.30}
]
""".strip(),
        encoding="utf-8",
    )

    from kalman_benchmark import load_sequence

    sequence = load_sequence(input_path)

    assert sequence.timestamps.tolist() == pytest.approx([0.0, 0.1])
    assert sequence.observed.tolist() == pytest.approx([[0.10, 0.20], [0.20, 0.30]])
    assert sequence.truth is None


def test_load_sequence_reads_csv_records(tmp_path):
    input_path = tmp_path / "sequence.csv"
    input_path.write_text(
        "timestamp,x,y\n0.0,0.10,0.20\n0.1,0.20,0.30\n",
        encoding="utf-8",
    )

    from kalman_benchmark import load_sequence

    sequence = load_sequence(input_path)

    assert sequence.timestamps.tolist() == pytest.approx([0.0, 0.1])
    assert sequence.observed.tolist() == pytest.approx([[0.10, 0.20], [0.20, 0.30]])
    assert sequence.truth is None
```

Also add this import near the top of `tests/test_kalman_benchmark.py`:

```python
import pytest
```

- [ ] **Step 2: Run the new loading tests to verify they fail**

Run:

```bash
python -m pytest tests/test_kalman_benchmark.py::test_load_sequence_reads_json_records tests/test_kalman_benchmark.py::test_load_sequence_reads_csv_records -v
```

Expected: FAIL with `ImportError` or `AttributeError` because `load_sequence` is not defined.

- [ ] **Step 3: Replace `kalman_benchmark.py` with CLI-enabled benchmark code**

Replace `kalman_benchmark.py` with this content:

```python
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from handos.kalman import FingertipKalman


@dataclass(frozen=True)
class SequenceData:
    timestamps: np.ndarray
    observed: np.ndarray
    truth: np.ndarray | None
    still_mask: np.ndarray
    motion_mask: np.ndarray


@dataclass(frozen=True)
class FilterOutputs:
    raw: np.ndarray
    ema: np.ndarray
    kalman: np.ndarray


def generate_synthetic_sequence(samples: int = 180, seed: int = 3) -> SequenceData:
    if samples < 30:
        raise ValueError("samples must be at least 30")

    rng = np.random.default_rng(seed)
    timestamps = np.arange(samples, dtype=float) / 30.0
    truth = np.zeros((samples, 2), dtype=float)

    motion_start = samples // 3
    motion_end = (samples * 2) // 3

    start = np.array([0.25, 0.45], dtype=float)
    end = np.array([0.75, 0.55], dtype=float)
    truth[:motion_start] = start

    motion_count = max(1, motion_end - motion_start)
    for index in range(motion_start, motion_end):
        fraction = (index - motion_start) / max(1, motion_count - 1)
        truth[index] = start + fraction * (end - start)

    truth[motion_end:] = end

    still_mask = np.zeros(samples, dtype=bool)
    still_mask[:motion_start] = True
    still_mask[motion_end:] = True
    motion_mask = ~still_mask

    observed = np.clip(truth + rng.normal(0.0, 0.012, size=truth.shape), 0.0, 1.0)

    return SequenceData(
        timestamps=timestamps,
        observed=observed,
        truth=truth,
        still_mask=still_mask,
        motion_mask=motion_mask,
    )


def load_sequence(path: str | Path) -> SequenceData:
    input_path = Path(path).expanduser()
    if not input_path.exists():
        raise ValueError(f"input file does not exist: {input_path}")

    if input_path.suffix.lower() == ".json":
        records = _load_json_records(input_path)
    elif input_path.suffix.lower() == ".csv":
        records = _load_csv_records(input_path)
    else:
        raise ValueError("input file must be .json or .csv")

    if not records:
        raise ValueError("input sequence must contain at least one record")

    timestamps = np.array([record["timestamp"] for record in records], dtype=float)
    observed = np.array([[record["x"], record["y"]] for record in records], dtype=float)
    _validate_loaded_arrays(timestamps, observed)

    still_mask = np.zeros(len(timestamps), dtype=bool)
    motion_mask = np.ones(len(timestamps), dtype=bool)

    return SequenceData(
        timestamps=timestamps,
        observed=observed,
        truth=None,
        still_mask=still_mask,
        motion_mask=motion_mask,
    )


def ema_filter(points: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    if len(points) == 0:
        raise ValueError("points must not be empty")

    filtered = np.zeros_like(points, dtype=float)
    filtered[0] = points[0]
    for index in range(1, len(points)):
        filtered[index] = alpha * points[index] + (1.0 - alpha) * filtered[index - 1]
    return filtered


def kalman_filter(points: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    if len(points) != len(timestamps):
        raise ValueError("points and timestamps must have the same length")
    if len(points) == 0:
        raise ValueError("points must not be empty")

    filter_ = FingertipKalman(
        process_noise=0.005,
        measurement_noise=0.03,
        dt=1 / 30,
        dead_zone_threshold=0.001,
    )
    output = np.zeros_like(points, dtype=float)
    for index, point in enumerate(points):
        output[index] = filter_.update(
            float(point[0]),
            float(point[1]),
            timestamp=float(timestamps[index]),
        )
    return output


def run_filters(sequence: SequenceData) -> FilterOutputs:
    return FilterOutputs(
        raw=np.array(sequence.observed, dtype=float),
        ema=ema_filter(sequence.observed),
        kalman=kalman_filter(sequence.observed, sequence.timestamps),
    )


def compute_metrics(
    sequence: SequenceData,
    outputs: FilterOutputs,
) -> dict[str, dict[str, float]]:
    if sequence.truth is None:
        return {
            "raw": {"jitter_rms": _path_smoothness(outputs.raw), "lag_rmse": float("nan")},
            "ema": {"jitter_rms": _path_smoothness(outputs.ema), "lag_rmse": float("nan")},
            "kalman": {
                "jitter_rms": _path_smoothness(outputs.kalman),
                "lag_rmse": float("nan"),
            },
        }

    return {
        "raw": {
            "jitter_rms": _rms_error(outputs.raw, sequence.truth, sequence.still_mask),
            "lag_rmse": _rms_error(outputs.raw, sequence.truth, sequence.motion_mask),
        },
        "ema": {
            "jitter_rms": _rms_error(outputs.ema, sequence.truth, sequence.still_mask),
            "lag_rmse": _rms_error(outputs.ema, sequence.truth, sequence.motion_mask),
        },
        "kalman": {
            "jitter_rms": _rms_error(outputs.kalman, sequence.truth, sequence.still_mask),
            "lag_rmse": _rms_error(outputs.kalman, sequence.truth, sequence.motion_mask),
        },
    }


def print_metrics(metrics: dict[str, dict[str, float]]) -> None:
    print("filter      jitter_rms    lag_rmse")
    print("------------------------------------")
    for name in ("raw", "ema", "kalman"):
        jitter = _format_metric(metrics[name]["jitter_rms"])
        lag = _format_metric(metrics[name]["lag_rmse"])
        print(f"{name:<10} {jitter:>10} {lag:>11}")


def plot_results(
    sequence: SequenceData,
    outputs: FilterOutputs,
    output_path: Path | None,
    show: bool,
) -> None:
    fig, axis = plt.subplots(figsize=(8, 6))
    if sequence.truth is not None:
        axis.plot(
            sequence.truth[:, 0],
            sequence.truth[:, 1],
            label="truth",
            color="black",
            linewidth=2,
        )
    axis.plot(outputs.raw[:, 0], outputs.raw[:, 1], label="raw", alpha=0.5)
    axis.plot(outputs.ema[:, 0], outputs.ema[:, 1], label="ema", alpha=0.8)
    axis.plot(outputs.kalman[:, 0], outputs.kalman[:, 1], label="kalman", alpha=0.9)
    axis.set_title("HandOS Kalman Benchmark")
    axis.set_xlabel("normalized x")
    axis.set_ylabel("normalized y")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.invert_yaxis()
    axis.grid(True, alpha=0.25)
    axis.legend()
    fig.tight_layout()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160)

    if show:
        plt.show()
    else:
        plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark HandOS Kalman filtering.")
    parser.add_argument("--input", type=Path, help="JSON or CSV landmark sequence")
    parser.add_argument("--samples", type=int, default=180, help="synthetic sample count")
    parser.add_argument("--seed", type=int, default=3, help="synthetic random seed")
    parser.add_argument("--output", type=Path, help="path for benchmark plot image")
    parser.add_argument("--no-show", action="store_true", help="do not open plot window")
    args = parser.parse_args(argv)

    sequence = (
        load_sequence(args.input)
        if args.input is not None
        else generate_synthetic_sequence(samples=args.samples, seed=args.seed)
    )
    outputs = run_filters(sequence)
    metrics = compute_metrics(sequence, outputs)
    print_metrics(metrics)
    plot_results(sequence, outputs, output_path=args.output, show=not args.no_show)
    return 0


def _load_json_records(input_path: Path) -> list[dict[str, float]]:
    with input_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list):
        raise ValueError("json input must be a list of records")
    return [_normalize_record(record) for record in data]


def _load_csv_records(input_path: Path) -> list[dict[str, float]]:
    with input_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        return [_normalize_record(record) for record in reader]


def _normalize_record(record: object) -> dict[str, float]:
    if not isinstance(record, dict):
        raise ValueError("each record must be an object with timestamp, x, and y")
    try:
        timestamp = float(record["timestamp"])
        x = float(record["x"])
        y = float(record["y"])
    except KeyError as exc:
        raise ValueError("records must include timestamp, x, and y") from exc
    except (TypeError, ValueError) as exc:
        raise ValueError("record timestamp, x, and y must be numeric") from exc
    return {"timestamp": timestamp, "x": x, "y": y}


def _validate_loaded_arrays(timestamps: np.ndarray, observed: np.ndarray) -> None:
    if not np.all(np.isfinite(timestamps)):
        raise ValueError("timestamps must be finite")
    if not np.all(np.isfinite(observed)):
        raise ValueError("observed points must be finite")
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("timestamps must increase monotonically")


def _rms_error(points: np.ndarray, reference: np.ndarray, mask: np.ndarray) -> float:
    selected = points[mask] - reference[mask]
    if len(selected) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(np.sum(selected * selected, axis=1))))


def _path_smoothness(points: np.ndarray) -> float:
    if len(points) < 2:
        return float("nan")
    deltas = np.diff(points, axis=0)
    return float(np.sqrt(np.mean(np.sum(deltas * deltas, axis=1))))


def _format_metric(value: float) -> str:
    if math.isnan(value):
        return "n/a"
    return f"{value:.6f}"


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run the loading tests to verify they pass**

Run:

```bash
python -m pytest tests/test_kalman_benchmark.py::test_load_sequence_reads_json_records tests/test_kalman_benchmark.py::test_load_sequence_reads_csv_records -v
```

Expected: PASS for both loading tests.

- [ ] **Step 5: Run the benchmark CLI**

Run:

```bash
python kalman_benchmark.py --samples 120 --seed 5 --no-show --output /tmp/handos_kalman_benchmark.png
```

Expected: the command exits `0`, prints a metrics table with rows for `raw`, `ema`, and `kalman`, and writes `/tmp/handos_kalman_benchmark.png`.

- [ ] **Step 6: Run all tests**

Run:

```bash
python -m pytest -v
```

Expected: PASS for all tests.

- [ ] **Step 7: Commit**

Run:

```bash
git add kalman_benchmark.py tests/test_kalman_benchmark.py
git commit -m "feat: add kalman benchmark cli"
```

Expected: commit succeeds.

## Task 7: Phase Verification

**Files:**
- Verify: `pyproject.toml`
- Verify: `handos/__init__.py`
- Verify: `handos/kalman.py`
- Verify: `kalman_benchmark.py`
- Verify: `tests/test_kalman.py`
- Verify: `tests/test_kalman_benchmark.py`

- [ ] **Step 1: Install the package in editable mode**

Run:

```bash
python -m pip install -e ".[dev]"
```

Expected: install completes successfully and pytest is available.

- [ ] **Step 2: Run the complete test suite**

Run:

```bash
python -m pytest -v
```

Expected: PASS for all tests.

- [ ] **Step 3: Run the synthetic benchmark artifact command**

Run:

```bash
python kalman_benchmark.py --samples 180 --seed 3 --no-show --output /tmp/handos_kalman_benchmark.png
```

Expected: the command exits `0`, prints:

```text
filter      jitter_rms    lag_rmse
------------------------------------
raw
ema
kalman
```

The exact numeric metrics can vary with NumPy, but the `kalman` row must include finite values for synthetic data.

- [ ] **Step 4: Confirm the benchmark image exists**

Run:

```bash
test -f /tmp/handos_kalman_benchmark.png
```

Expected: exit code `0`.

- [ ] **Step 5: Confirm there are no uncommitted changes**

Run:

```bash
git status --short
```

Expected: no output.

## Self-Review Result

Spec coverage:

- Project scaffold: Task 1.
- `handos/kalman.py`: Tasks 1 through 4.
- constructor signature with three required arguments and keyword-only dead-zone setting: Task 1.
- timestamp-based `dt`: Task 2.
- four-state transition and observation model: Task 2.
- one-frame prediction: Task 3.
- dead-zone velocity locking: Task 3.
- adaptive measurement noise: Task 4.
- benchmark synthetic replay, EMA, Kalman path, metrics, and plot: Tasks 5 and 6.
- benchmark JSON/CSV loading and input validation: Task 6.
- deterministic tests independent of camera, MediaPipe, OpenCV, and HID: Tasks 1 through 6.

Incomplete-marker scan:

- No plan step contains banned incomplete markers, incomplete file paths, or undefined function names used by a later step.

Type consistency:

- `FingertipKalman.update()` and `FingertipKalman.predict()` consistently return `tuple[float, float]`.
- `SequenceData` and `FilterOutputs` are defined before tests import them.
- `load_sequence`, `generate_synthetic_sequence`, `run_filters`, and `compute_metrics` names match all benchmark tests.
