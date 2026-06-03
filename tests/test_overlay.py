from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from handos.engine import Snapshot
from handos.overlay import draw_overlay


@dataclass
class _LM:
    x: float
    y: float
    z: float = 0.0


def test_draw_overlay_returns_modified_frame():
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    lm = [_LM(0.5, 0.5) for _ in range(21)]
    snap = Snapshot(
        landmarks=lm, prediction=(160.0, 90.0), primitives=("POINT",),
        last_action="cursor_control", mode="default", control="cursor",
        tracking_state="TRACKING", fps=30.0,
    )
    out = draw_overlay(frame.copy(), snap)
    assert out.shape == frame.shape
    assert out.sum() > 0  # something was drawn


def test_draw_overlay_handles_no_landmarks():
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    snap = Snapshot(
        landmarks=None, prediction=None, primitives=(), last_action=None,
        mode="default", control=None, tracking_state="LOST", fps=0.0,
    )
    out = draw_overlay(frame.copy(), snap)  # must not raise
    assert out.shape == frame.shape
