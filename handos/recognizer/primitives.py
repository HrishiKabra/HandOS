from __future__ import annotations

import numpy as np

from ..constants import (
    DEFAULT_FINGER_EXTEND_RATIO,
    DEFAULT_PINCH_THRESHOLD,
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
