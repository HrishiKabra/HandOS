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
        self.last_residual_px = 0.0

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
        # Never command the cursor off-display. estimateAffinePartial2D is a
        # similarity transform (uniform scale), so an aspect-mismatched
        # calibration can push the mapped point past an edge; clamp it.
        return (min(max(sx, 0.0), float(w)), min(max(sy, 0.0), float(h)))


__all__ = ["CursorTracker"]
