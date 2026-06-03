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


def test_draw_overlay_renders_two_hands():
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    lm = [_LM(0.5, 0.5) for _ in range(21)]
    snap = Snapshot(
        landmarks=lm, prediction=None, primitives=("POINT",), last_action=None,
        mode="default", control="cursor", tracking_state="TRACKING", fps=30.0,
        hands=[{"handedness": "right", "landmarks": lm, "primitives": ("POINT",), "control": "cursor"},
               {"handedness": "left", "landmarks": lm, "primitives": ("PINCH",), "control": None}],
    )
    out = draw_overlay(frame.copy(), snap)
    assert out.sum() > 0


def test_prediction_dot_maps_screen_coords_into_frame():
    # Regression for the overlay prediction-dot placement: a screen-space
    # prediction must map into frame pixels via extras screen_w/h, not pin to
    # the frame edge.
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    snap = Snapshot(
        landmarks=None, prediction=(960.0, 540.0), primitives=(), last_action=None,
        mode="default", control="cursor", tracking_state="TRACKING", fps=30.0,
        extras={"screen_w": 1920, "screen_h": 1080},
    )
    out = draw_overlay(frame.copy(), snap)
    # Magenta dot (BGR 255,0,255) should sit near frame center (160, 90),
    # NOT at the right edge (~319).
    ys, xs = np.where((out[:, :, 0] > 150) & (out[:, :, 2] > 150) & (out[:, :, 1] < 80))
    assert xs.size > 0
    assert 140 <= xs.mean() <= 180
    assert 70 <= ys.mean() <= 110
