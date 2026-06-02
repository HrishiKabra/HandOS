from __future__ import annotations

import math

import numpy as np

MIN_COVARIANCE = 1e-9
LOW_INNOVATION_THRESHOLD = 0.01
HIGH_INNOVATION_THRESHOLD = 0.08
MIN_MEASUREMENT_NOISE_SCALE = 0.5
MAX_MEASUREMENT_NOISE_SCALE = 8.0
# Velocity starts unobserved; higher uncertainty prevents adaptive high
# measurement noise from under-estimating early one-frame-ahead compensation.
INITIAL_VELOCITY_COVARIANCE = 4.0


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
        self._identity = np.eye(4)
        self._observation_matrix = np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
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
        return (float(self._state[2]), float(self._state[3]))

    def update(self, x: float, y: float, timestamp: float) -> tuple[float, float]:
        measurement_x = self._validate_finite("measurement x", x)
        measurement_y = self._validate_finite("measurement y", y)
        timestamp = self._validate_finite("timestamp", timestamp)

        if self._state is None:
            self._state = np.array([measurement_x, measurement_y, 0.0, 0.0])
            self._covariance = np.diag(
                [1.0, 1.0, INITIAL_VELOCITY_COVARIANCE, INITIAL_VELOCITY_COVARIANCE],
            )
            self._last_timestamp = timestamp
            return self.predict()

        if timestamp <= self._last_timestamp:
            raise ValueError("timestamp must increase monotonically")

        self._current_dt = timestamp - self._last_timestamp
        self._last_timestamp = timestamp
        transition = self._transition_matrix(self._current_dt)
        process_covariance = self._process_covariance(self._current_dt)
        measurement = np.array([measurement_x, measurement_y])
        predicted_state = transition @ self._state
        predicted_covariance = (
            transition @ self._covariance @ transition.T + process_covariance
        )
        innovation = measurement - self._observation_matrix @ predicted_state
        self._last_innovation_norm = float(np.linalg.norm(innovation))
        self._measurement_noise_scale = self._adaptive_measurement_noise_scale(
            self._last_innovation_norm,
        )
        innovation_covariance = (
            self._observation_matrix
            @ predicted_covariance
            @ self._observation_matrix.T
        )
        measurement_covariance = self._measurement_covariance()
        innovation_covariance = innovation_covariance + measurement_covariance
        kalman_gain = np.linalg.solve(
            innovation_covariance,
            (predicted_covariance @ self._observation_matrix.T).T,
        ).T
        residual_update = self._identity - kalman_gain @ self._observation_matrix
        self._state = predicted_state + kalman_gain @ innovation
        self._covariance = (
            residual_update @ predicted_covariance @ residual_update.T
            + kalman_gain @ measurement_covariance @ kalman_gain.T
        )
        self._apply_dead_zone()
        return self.predict()

    def predict(self) -> tuple[float, float]:
        if self._state is None:
            return (0.0, 0.0)
        predicted_state = self._transition_matrix(self._current_dt) @ self._state
        return (
            float(self._clip01(predicted_state[0])),
            float(self._clip01(predicted_state[1])),
        )

    def reset(self) -> None:
        self._state: np.ndarray | None = None
        self._covariance = np.eye(4)
        self._last_timestamp: float | None = None
        self._current_dt = self.default_dt
        self._measurement_noise_scale = 1.0
        self._last_innovation_norm = 0.0

    @staticmethod
    def _transition_matrix(dt: float) -> np.ndarray:
        return np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        )

    def _process_covariance(self, dt: float) -> np.ndarray:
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
        )

    def _measurement_covariance(self) -> np.ndarray:
        variance = max(
            self.measurement_noise * self._measurement_noise_scale,
            MIN_COVARIANCE,
        )
        return np.eye(2) * variance

    def _adaptive_measurement_noise_scale(self, innovation_norm: float) -> float:
        if innovation_norm <= LOW_INNOVATION_THRESHOLD:
            return MIN_MEASUREMENT_NOISE_SCALE
        if innovation_norm >= HIGH_INNOVATION_THRESHOLD:
            return MAX_MEASUREMENT_NOISE_SCALE

        threshold_span = HIGH_INNOVATION_THRESHOLD - LOW_INNOVATION_THRESHOLD
        interpolation_fraction = (
            innovation_norm - LOW_INNOVATION_THRESHOLD
        ) / threshold_span
        scale_span = MAX_MEASUREMENT_NOISE_SCALE - MIN_MEASUREMENT_NOISE_SCALE
        return MIN_MEASUREMENT_NOISE_SCALE + interpolation_fraction * scale_span

    def _apply_dead_zone(self) -> None:
        if self._state is None:
            return

        speed = math.hypot(float(self._state[2]), float(self._state[3]))
        if speed < self.dead_zone_threshold:
            self._state[2] = 0.0
            self._state[3] = 0.0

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
