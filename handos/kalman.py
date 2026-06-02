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
