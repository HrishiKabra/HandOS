from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from handos.calibration import compute_affine
from handos.cursor import CursorTracker
from handos.hid.macos import MacOSHID, ScrollMomentum


@dataclass
class _LM:
    x: float
    y: float
    z: float = 0.0


def _hand(ix, iy):
    pts = [_LM(0.5, 0.5) for _ in range(21)]
    pts[8] = _LM(ix, iy)
    return pts


def test_calibrated_drag_path_moves_cursor_across_screen():
    cam = [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)]
    screen = [(0, 0), (1440, 0), (1440, 900), (0, 900)]
    matrix = compute_affine(cam, screen)
    hid = MacOSHID(dry_run=True)
    tracker = CursorTracker(
        hid, matrix, screen_size=(1440, 900),
        deadzone_px=1.0, measurement_noise=0.0001,
    )
    for i in range(30):
        f = i / 29.0
        tracker.update(_hand(0.1 + 0.8 * f, 0.1 + 0.8 * f), dt=1 / 30)
    moves = [e for e in hid.events if e[0] == "move"]
    assert moves[-1][1] > moves[0][1]  # moved right
    assert moves[-1][2] > moves[0][2]  # moved down
    # Clamp guarantees exact display bounds even under aspect-mismatched calib.
    assert all(0.0 <= e[1] <= 1440.0 and 0.0 <= e[2] <= 900.0 for e in moves)


def test_momentum_emits_then_settles():
    hid = MacOSHID(dry_run=True)
    m = ScrollMomentum(hid, decay=0.85, min_speed=0.5, duration_s=0.4)
    m.start(0.0, 30.0)
    ticks = 0
    while m.active and ticks < 100:
        m.tick(1 / 30)
        ticks += 1
    scrolls = [e for e in hid.events if e[0] == "scroll"]
    assert len(scrolls) >= 3
    assert abs(scrolls[-1][2]) < abs(scrolls[0][2])  # decayed
