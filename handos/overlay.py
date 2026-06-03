from __future__ import annotations

from typing import Any

import numpy as np

# MediaPipe hand skeleton connections.
_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


def _px(point, w, h):
    x = float(point.x if hasattr(point, "x") else point[0])
    y = float(point.y if hasattr(point, "y") else point[1])
    return int(x * w), int(y * h)


def draw_overlay(frame: np.ndarray, snapshot) -> np.ndarray:
    import cv2  # type: ignore[import-not-found]

    h, w = frame.shape[:2]
    hand_lms = [hv["landmarks"] for hv in getattr(snapshot, "hands", []) if hv["landmarks"] is not None]
    if not hand_lms and snapshot.landmarks is not None:
        hand_lms = [snapshot.landmarks]
    for lm in hand_lms:
        for a, b in _CONNECTIONS:
            cv2.line(frame, _px(lm[a], w, h), _px(lm[b], w, h), (0, 200, 0), 1)
        for point in lm:
            cv2.circle(frame, _px(point, w, h), 3, (0, 255, 255), -1)
    if snapshot.prediction is not None:
        px = (int(snapshot.prediction[0] * w / max(snapshot.extras.get("screen_w", w), 1)),
              int(snapshot.prediction[1] * h / max(snapshot.extras.get("screen_h", h), 1)))
        cv2.circle(frame, (min(px[0], w - 1), min(px[1], h - 1)), 5, (255, 0, 255), 2)
    label = f"{snapshot.mode} | {snapshot.tracking_state} | {snapshot.fps:.0f}fps"
    gesture = ",".join(snapshot.primitives) or "-"
    cv2.putText(frame, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, gesture, (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return frame


class OverlayWindow:
    """On-device OpenCV display window (validated on the user's Mac)."""

    def __init__(self, name: str = "HandOS") -> None:
        self.name = name
        self._cv2: Any | None = None

    def show(self, frame: np.ndarray) -> bool:
        import cv2  # type: ignore[import-not-found]

        self._cv2 = cv2
        cv2.imshow(self.name, frame)
        return (cv2.waitKey(1) & 0xFF) not in (27, ord("q"))

    def close(self) -> None:
        if self._cv2 is not None:
            try:
                self._cv2.destroyWindow(self.name)
            except Exception:  # noqa: BLE001, S110
                pass


__all__ = ["draw_overlay", "OverlayWindow"]
