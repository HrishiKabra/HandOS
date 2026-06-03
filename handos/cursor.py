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
