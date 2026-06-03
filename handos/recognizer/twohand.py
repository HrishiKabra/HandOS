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
