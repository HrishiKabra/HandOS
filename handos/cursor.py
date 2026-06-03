from __future__ import annotations

import math
from typing import Any

import numpy as np

from .calibration import apply_transform
from .constants import (
    DEFAULT_CURSOR_DEAD_ZONE,
    DEFAULT_CURSOR_LANDMARK,
    DEFAULT_CURSOR_MEASUREMENT_NOISE,
    DEFAULT_CURSOR_PROCESS_NOISE,
    DEFAULT_CURSOR_SPEED,
    DEFAULT_KALMAN_DT,
    DEFAULT_SCREEN_SIZE,
)
from .kalman import KalmanCV


class CursorTracker:
    """Map hand landmarks to calibrated relative HID cursor movement."""

    def __init__(
        self,
        hid: Any,
        matrix: Any | None = None,
        *,
        screen_size: tuple[int, int] | None = None,
        cursor_speed: float = DEFAULT_CURSOR_SPEED,
        process_noise: float = DEFAULT_CURSOR_PROCESS_NOISE,
        measurement_noise: float = DEFAULT_CURSOR_MEASUREMENT_NOISE,
        dead_zone: float = DEFAULT_CURSOR_DEAD_ZONE,
        cursor_landmark: int = DEFAULT_CURSOR_LANDMARK,
    ) -> None:
        self.hid = hid
        self.screen_size = self._resolve_screen_size(screen_size)
        self.matrix = self._resolve_matrix(matrix, self.screen_size)
        self.cursor_speed = self._validate_non_negative("cursor_speed", cursor_speed)
        self.dead_zone = self._validate_non_negative("dead_zone", dead_zone)
        self.cursor_landmark = self._validate_landmark_index(cursor_landmark)
        self.active = True
        self._previous_screen_position: tuple[float, float] | None = None
        self._last_timestamp: float | None = None
        self._kalman = KalmanCV(
            process_noise=process_noise,
            measurement_noise=measurement_noise,
        )

    def update(self, landmarks: Any, timestamp: float) -> tuple[float, float] | None:
        if not self.active:
            return None

        x, y = self._extract_landmark_xy(landmarks, self.cursor_landmark)
        if self._last_timestamp is None:
            dt = DEFAULT_KALMAN_DT
        else:
            dt = max(timestamp - self._last_timestamp, 1e-6)
        self._last_timestamp = timestamp
        normalized = self._kalman.update((x, y), dt=dt)
        screen_position = apply_transform(self.matrix, normalized)

        if self._previous_screen_position is None:
            self._previous_screen_position = screen_position
            return screen_position

        previous_x, previous_y = self._previous_screen_position
        dx = screen_position[0] - previous_x
        dy = screen_position[1] - previous_y
        self._previous_screen_position = screen_position

        if math.hypot(dx, dy) <= self.dead_zone:
            return screen_position

        self.hid.move_relative(dx * self.cursor_speed, dy * self.cursor_speed)
        return screen_position

    def set_cursor_landmark(self, index: int) -> None:
        next_index = self._validate_landmark_index(index)
        if next_index == self.cursor_landmark:
            return
        self.cursor_landmark = next_index
        self._reset_tracking()

    def set_active(self, active: bool) -> None:
        next_active = bool(active)
        if next_active == self.active:
            return
        self.active = next_active
        self._reset_tracking()

    def reset(self) -> None:
        self._reset_tracking()

    def _reset_tracking(self) -> None:
        self._previous_screen_position = None
        self._last_timestamp = None
        self._kalman.x = None
        self._kalman.P = None

    @staticmethod
    def _resolve_screen_size(screen_size: tuple[int, int] | None) -> tuple[int, int]:
        if screen_size is None:
            return DEFAULT_SCREEN_SIZE
        width, height = screen_size
        width = int(width)
        height = int(height)
        if width <= 0 or height <= 0:
            raise ValueError("screen_size must contain positive width and height")
        return (width, height)

    @staticmethod
    def _resolve_matrix(matrix: Any | None, screen_size: tuple[int, int]) -> np.ndarray:
        if matrix is not None:
            values = np.asarray(matrix, dtype=float)
            if values.shape != (3, 3):
                raise ValueError("calibration matrix must have shape (3, 3)")
            if not np.all(np.isfinite(values)):
                raise ValueError("calibration matrix must contain only finite values")
            return values
        width, height = screen_size
        return np.array(
            [
                [float(width), 0.0, 0.0],
                [0.0, float(height), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )

    @classmethod
    def _extract_landmark_xy(cls, landmarks: Any, index: int) -> tuple[float, float]:
        try:
            point = landmarks[index]
        except (TypeError, IndexError, KeyError) as exc:
            raise ValueError("landmarks must contain the selected cursor landmark") from exc

        if all(hasattr(point, attr) for attr in ("x", "y")):
            x = getattr(point, "x")
            y = getattr(point, "y")
        else:
            try:
                x = point[0]
                y = point[1]
            except (TypeError, IndexError) as exc:
                raise ValueError("cursor landmark must expose x and y coordinates") from exc

        x = cls._validate_finite("landmark x", x)
        y = cls._validate_finite("landmark y", y)
        return (x, y)

    @staticmethod
    def _validate_landmark_index(index: int) -> int:
        if not isinstance(index, int) or isinstance(index, bool):
            raise ValueError("cursor landmark must be an integer")
        if index < 0 or index > 20:
            raise ValueError("cursor landmark must be between 0 and 20")
        return index

    @staticmethod
    def _validate_finite(name: str, value: Any) -> float:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name} must be finite")
        return number

    @classmethod
    def _validate_non_negative(cls, name: str, value: Any) -> float:
        number = cls._validate_finite(name, value)
        if number < 0:
            raise ValueError(f"{name} must be non-negative")
        return number


__all__ = ["CursorTracker"]
