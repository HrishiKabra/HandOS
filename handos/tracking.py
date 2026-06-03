from __future__ import annotations

from .constants import DEFAULT_COAST_FRAMES


class TrackingState:
    """Tracks hand presence with a coast budget before declaring HAND_LOST.

    States: TRACKING (hand present), COASTING (briefly absent, predict-only),
    LOST (absent beyond the coast budget; suppress gestures, freeze cursor).
    """

    def __init__(self, coast_frames: int = DEFAULT_COAST_FRAMES) -> None:
        self.coast_frames = int(coast_frames)
        self._misses = 0
        self.state = "LOST"

    @property
    def tracking(self) -> bool:
        return self.state in ("TRACKING", "COASTING")

    def update(self, *, present: bool) -> str:
        if present:
            self._misses = 0
            self.state = "TRACKING"
        else:
            self._misses += 1
            self.state = "COASTING" if self._misses <= self.coast_frames else "LOST"
        return self.state

    def reset(self) -> None:
        self._misses = 0
        self.state = "LOST"


__all__ = ["TrackingState"]
