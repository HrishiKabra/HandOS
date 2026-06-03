from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from handos.cursor import CursorTracker
from handos.hid.macos import MacOSHID


@dataclass
class _LM:
    x: float
    y: float
    z: float = 0.0


def _hand(index_xy):
    pts = [_LM(0.5, 0.5) for _ in range(21)]
    pts[8] = _LM(index_xy[0], index_xy[1])
    return pts


def _identity_affine(w, h):
    return np.array([[w, 0.0, 0.0], [0.0, h, 0.0]])


def test_cursor_emits_move_after_warmup():
    hid = MacOSHID(dry_run=True)
    tracker = CursorTracker(
        hid, _identity_affine(1000, 800), screen_size=(1000, 800),
        deadzone_px=1.0, measurement_noise=0.0001,
    )
    for i in range(15):
        tracker.update(_hand((0.2 + 0.02 * i, 0.5)), dt=1 / 30)
    moves = [e for e in hid.events if e[0] == "move"]
    assert moves, "expected at least one move event"
    assert 200 <= moves[-1][1] <= 520


def test_cursor_deadzone_suppresses_microjitter():
    hid = MacOSHID(dry_run=True)
    tracker = CursorTracker(
        hid, _identity_affine(1000, 800), screen_size=(1000, 800),
        deadzone_px=50.0, measurement_noise=0.0001,
    )
    tracker.update(_hand((0.5, 0.5)), dt=1 / 30)
    before = len([e for e in hid.events if e[0] == "move"])
    for _ in range(10):
        tracker.update(_hand((0.5001, 0.5001)), dt=1 / 30)
    after = len([e for e in hid.events if e[0] == "move"])
    assert after == before


def test_cursor_clamps_to_screen_bounds():
    # estimateAffinePartial2D is uniform-scale; an aspect-mismatched mapping
    # can push the point off-screen. The tracker must clamp to [0,w]x[0,h].
    hid = MacOSHID(dry_run=True)
    big = np.array([[4000.0, 0.0, 0.0], [0.0, 800.0, 0.0]])
    tracker = CursorTracker(
        hid, big, screen_size=(1000, 800),
        deadzone_px=0.0, measurement_noise=0.0001,
    )
    for i in range(15):
        tracker.update(_hand((0.2 + 0.02 * i, 0.5)), dt=1 / 30)
    moves = [e for e in hid.events if e[0] == "move"]
    assert moves
    assert all(0.0 <= e[1] <= 1000.0 for e in moves)
    assert all(0.0 <= e[2] <= 800.0 for e in moves)


def test_cursor_inactive_does_not_move():
    hid = MacOSHID(dry_run=True)
    tracker = CursorTracker(
        hid, _identity_affine(1000, 800), screen_size=(1000, 800),
    )
    tracker.set_active(False)
    tracker.update(_hand((0.3, 0.6)), dt=1 / 30)
    assert not [e for e in hid.events if e[0] == "move"]


def test_cursor_exposes_smoothing_residual():
    hid = MacOSHID(dry_run=True)
    tracker = CursorTracker(
        hid, _identity_affine(1000, 800), screen_size=(1000, 800),
        deadzone_px=0.0, measurement_noise=0.05,
    )
    # Feed a jump; the Kalman lags the raw measurement, so residual > 0.
    tracker.update(_hand((0.2, 0.2)), dt=1 / 30)
    tracker.update(_hand((0.8, 0.8)), dt=1 / 30)
    assert tracker.last_residual_px >= 0.0
    assert isinstance(tracker.last_residual_px, float)


def test_oneeuro_is_default_and_smooths():
    hid = MacOSHID(dry_run=True)
    tracker = CursorTracker(
        hid, _identity_affine(1000, 800), screen_size=(1000, 800), deadzone_px=0.0,
    )
    assert tracker.smoothing == "oneeuro"
    # Jittery input around a point -> output varies less than the raw input.
    import numpy as np
    rng = np.random.default_rng(0)
    outs = []
    for _ in range(60):
        jx = 0.5 + float(rng.normal(0, 0.02))
        jy = 0.5 + float(rng.normal(0, 0.02))
        outs.append(tracker._smooth(jx, jy, dt=1 / 30))
    xs = [o[0] for o in outs[20:]]
    assert np.std(xs) < 0.02  # smoothed below the input jitter std


def test_kalman_smoother_still_available():
    hid = MacOSHID(dry_run=True)
    tracker = CursorTracker(
        hid, _identity_affine(1000, 800), screen_size=(1000, 800),
        smoothing="kalman", measurement_noise=0.01,
    )
    assert tracker.smoothing == "kalman"
    for i in range(10):
        tracker.update(_hand((0.3 + 0.02 * i, 0.5)), dt=1 / 30)
    assert any(e[0] == "move" for e in hid.events)
