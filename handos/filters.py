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
