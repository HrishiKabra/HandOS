from __future__ import annotations

import numpy as np

from ..constants import (
    DEFAULT_FINGER_EXTEND_RATIO,
    DEFAULT_PINCH_THRESHOLD,
    DEFAULT_STABILIZE_OFF_FRAMES,
    DEFAULT_STABILIZE_ON_FRAMES,
    DEFAULT_SWIPE_MIN_TRAVEL,
    DEFAULT_SWIPE_VELOCITY,
    DEFAULT_THUMB_EXTEND_RATIO,
)

# MediaPipe hand landmark indices.
WRIST = 0
THUMB_IP = 3
THUMB_TIP = 4
THUMB_MCP = 2
INDEX_TIP = 8
INDEX_PIP = 6
INDEX_MCP = 5
MIDDLE_TIP = 12
MIDDLE_PIP = 10
MIDDLE_MCP = 9
RING_TIP = 16
RING_PIP = 14
RING_MCP = 13
PINKY_TIP = 20
PINKY_PIP = 18
PINKY_MCP = 17


def _xy(landmarks, idx) -> np.ndarray:
    p = landmarks[idx]
    if hasattr(p, "x"):
        return np.array([float(p.x), float(p.y)])
    return np.array([float(p[0]), float(p[1])])


def finger_extended(landmarks, tip_idx, pip_idx, mcp_idx) -> bool:
    wrist = _xy(landmarks, WRIST)
    tip_dist = np.linalg.norm(_xy(landmarks, tip_idx) - wrist)
    pip_dist = np.linalg.norm(_xy(landmarks, pip_idx) - wrist)
    return bool(tip_dist > pip_dist * DEFAULT_FINGER_EXTEND_RATIO)


def thumb_extended(landmarks) -> bool:
    mcp = _xy(landmarks, THUMB_MCP)
    tip_dist = np.linalg.norm(_xy(landmarks, THUMB_TIP) - mcp)
    ip_dist = np.linalg.norm(_xy(landmarks, THUMB_IP) - mcp)
    return bool(tip_dist > ip_dist * DEFAULT_THUMB_EXTEND_RATIO)


def pinch_distance(landmarks) -> float:
    return float(np.linalg.norm(_xy(landmarks, THUMB_TIP) - _xy(landmarks, INDEX_TIP)))


POSE_PRIMITIVES = (
    "POINT",
    "TWO_FINGER",
    "OPEN_PALM",
    "FIST",
    "L_SHAPE",
    "THUMBS_UP",
    "PINCH",
)
SWIPE_PRIMITIVES = ("SWIPE_LEFT", "SWIPE_RIGHT", "SWIPE_UP", "SWIPE_DOWN")
ALL_PRIMITIVES = POSE_PRIMITIVES + SWIPE_PRIMITIVES
COMBINED_PRIMITIVES = ("ZOOM_IN", "ZOOM_OUT")


class PrimitiveRecognizer:
    """Classifies a single frame of landmarks into a set of primitives."""

    def __init__(
        self,
        *,
        pinch_threshold: float = DEFAULT_PINCH_THRESHOLD,
        swipe_velocity: float = DEFAULT_SWIPE_VELOCITY,
        swipe_min_travel: float = DEFAULT_SWIPE_MIN_TRAVEL,
    ) -> None:
        self.pinch_threshold = float(pinch_threshold)
        self.swipe_velocity = float(swipe_velocity)
        self.swipe_min_travel = float(swipe_min_travel)
        self._prev_wrist: tuple[float, float, float] | None = None

    def reset(self) -> None:
        self._prev_wrist = None

    def detect(self, landmarks, timestamp_ms: float) -> set[str]:
        idx = finger_extended(landmarks, INDEX_TIP, INDEX_PIP, INDEX_MCP)
        mid = finger_extended(landmarks, MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP)
        rng = finger_extended(landmarks, RING_TIP, RING_PIP, RING_MCP)
        pky = finger_extended(landmarks, PINKY_TIP, PINKY_PIP, PINKY_MCP)
        thb = thumb_extended(landmarks)
        pinched = pinch_distance(landmarks) < self.pinch_threshold

        prims: set[str] = set()
        if pinched:
            prims.add("PINCH")
        if idx and not mid and not rng and not pky and not thb:
            prims.add("POINT")
        if idx and mid and not rng and not pky:
            prims.add("TWO_FINGER")
        if idx and mid and rng and pky and thb:
            prims.add("OPEN_PALM")
        # A pinch (thumb tip on a curled index) can look fist-like; exclude it so
        # a left-click pinch never also reads as a right-click fist.
        if not idx and not mid and not rng and not pky and not thb and not pinched:
            prims.add("FIST")
        # L_SHAPE is thumb+index spread apart; a pinch (tips together) is not L.
        if idx and thb and not mid and not rng and not pky and not pinched:
            prims.add("L_SHAPE")
        # A pinch (thumb tip touching a curled index tip) is not a thumbs-up.
        if thb and not idx and not mid and not rng and not pky and not pinched:
            prims.add("THUMBS_UP")

        prims |= self._detect_swipe(landmarks, timestamp_ms)

        if not prims:
            prims.add("UNKNOWN")
        return prims

    def _detect_swipe(self, landmarks, timestamp_ms: float) -> set[str]:
        wrist = _xy(landmarks, WRIST)
        prev = self._prev_wrist
        self._prev_wrist = (float(wrist[0]), float(wrist[1]), float(timestamp_ms))
        if prev is None:
            return set()
        dt_s = (timestamp_ms - prev[2]) / 1000.0
        if dt_s <= 0:
            return set()
        dx = wrist[0] - prev[0]
        dy = wrist[1] - prev[1]
        out: set[str] = set()
        if abs(dx) >= self.swipe_min_travel and abs(dx) >= abs(dy):
            if abs(dx) / dt_s >= self.swipe_velocity:
                out.add("SWIPE_RIGHT" if dx > 0 else "SWIPE_LEFT")
        if abs(dy) >= self.swipe_min_travel and abs(dy) > abs(dx):
            if abs(dy) / dt_s >= self.swipe_velocity:
                out.add("SWIPE_DOWN" if dy > 0 else "SWIPE_UP")
        return out


class PrimitiveStabilizer:
    """Temporal debounce over per-frame primitive sets.

    A primitive becomes active only after it is present for `on_frames`
    consecutive frames, and stays active until it is absent for `off_frames`
    consecutive frames. This suppresses single-frame misclassifications (the
    common one being POINT briefly reading as L_SHAPE when the thumb crosses
    the extension threshold) without adding noticeable latency.
    """

    def __init__(
        self,
        on_frames: int = DEFAULT_STABILIZE_ON_FRAMES,
        off_frames: int = DEFAULT_STABILIZE_OFF_FRAMES,
    ) -> None:
        self.on_frames = int(on_frames)
        self.off_frames = int(off_frames)
        self._present: dict[str, int] = {}
        self._absent: dict[str, int] = {}
        self._active: set[str] = set()

    def reset(self) -> None:
        self._present.clear()
        self._absent.clear()
        self._active.clear()

    def update(self, primitives) -> set[str]:
        primitives = set(primitives)
        for name in primitives:
            self._present[name] = self._present.get(name, 0) + 1
            self._absent[name] = 0
            if self._present[name] >= self.on_frames:
                self._active.add(name)
        for name in set(self._present) | set(self._active):
            if name not in primitives:
                self._absent[name] = self._absent.get(name, 0) + 1
                self._present[name] = 0
                if self._absent[name] >= self.off_frames:
                    self._active.discard(name)
        return set(self._active)
