from __future__ import annotations

import numpy as np
import pytest

from handos.recognizer.primitives import (
    finger_extended,
    pinch_distance,
    thumb_extended,
)

WRIST = 0


def _base_hand():
    # 21 points; wrist at bottom-center, MCPs in a row above it.
    lm = np.tile(np.array([0.5, 0.95]), (21, 1)).astype(float)
    lm[2] = [0.42, 0.85]   # THUMB_MCP
    lm[3] = [0.40, 0.82]   # THUMB_IP
    lm[5] = [0.50, 0.70]   # INDEX_MCP
    lm[9] = [0.55, 0.70]   # MIDDLE_MCP
    lm[13] = [0.60, 0.71]  # RING_MCP
    lm[17] = [0.65, 0.73]  # PINKY_MCP
    return lm


def _extend(lm, tip, pip, mcp):
    lm[pip] = lm[mcp] + [0.0, -0.12]
    lm[tip] = lm[mcp] + [0.0, -0.28]


def _curl(lm, tip, pip, mcp):
    lm[pip] = lm[mcp] + [0.0, -0.10]
    lm[tip] = lm[mcp] + [0.0, 0.06]


def test_finger_extended_true_when_tip_far_from_wrist():
    lm = _base_hand()
    _extend(lm, 8, 6, 5)
    assert finger_extended(lm, 8, 6, 5) is True


def test_finger_extended_false_when_curled():
    lm = _base_hand()
    _curl(lm, 8, 6, 5)
    assert finger_extended(lm, 8, 6, 5) is False


def test_thumb_extended_true_when_tip_far_from_mcp():
    lm = _base_hand()
    lm[4] = [0.30, 0.78]
    assert thumb_extended(lm) is True


def test_pinch_distance_measures_thumb_to_index():
    lm = _base_hand()
    lm[4] = [0.50, 0.50]
    lm[8] = [0.53, 0.54]
    assert pinch_distance(lm) == pytest.approx(0.05, abs=1e-9)


from handos.recognizer.primitives import PrimitiveRecognizer


def _hand(*, idx=False, mid=False, rng=False, pky=False, thb=False, pinch=False):
    lm = _base_hand()
    for ext, (t, p, m) in zip(
        (idx, mid, rng, pky),
        ((8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)),
    ):
        (_extend if ext else _curl)(lm, t, p, m)
    lm[4] = [0.30, 0.78] if thb else [0.46, 0.84]
    if pinch:
        lm[4] = lm[8] + [0.01, 0.01]
    return lm


def _classify(lm):
    return PrimitiveRecognizer().detect(lm, timestamp_ms=0.0)


def test_point():
    assert "POINT" in _classify(_hand(idx=True))
    assert "L_SHAPE" not in _classify(_hand(idx=True))


def test_two_finger():
    assert "TWO_FINGER" in _classify(_hand(idx=True, mid=True))


def test_open_palm():
    assert "OPEN_PALM" in _classify(_hand(idx=True, mid=True, rng=True, pky=True, thb=True))


def test_fist():
    assert "FIST" in _classify(_hand())


def test_l_shape_excludes_pinch():
    prims = _classify(_hand(idx=True, thb=True))
    assert "L_SHAPE" in prims
    assert "PINCH" not in prims


def test_thumbs_up():
    assert "THUMBS_UP" in _classify(_hand(thb=True))


def test_pinch_not_lshape():
    prims = _classify(_hand(idx=True, pinch=True))
    assert "PINCH" in prims
    assert "L_SHAPE" not in prims


def test_ambiguous_is_unknown():
    # index + pinky only (a "rock" sign) maps to no defined class.
    assert _classify(_hand(idx=True, pky=True)) == {"UNKNOWN"}


def _flat_hand_at(wx, wy):
    lm = _base_hand()
    lm[WRIST] = [wx, wy]
    return lm


def test_fast_rightward_motion_emits_swipe_right():
    r = PrimitiveRecognizer()
    r.detect(_flat_hand_at(0.2, 0.5), timestamp_ms=0.0)
    prims = r.detect(_flat_hand_at(0.55, 0.5), timestamp_ms=50.0)  # 0.35 in 50ms = 7/s
    assert "SWIPE_RIGHT" in prims


def test_slow_motion_does_not_swipe():
    r = PrimitiveRecognizer()
    r.detect(_flat_hand_at(0.20, 0.5), timestamp_ms=0.0)
    prims = r.detect(_flat_hand_at(0.205, 0.5), timestamp_ms=50.0)
    assert not any(p.startswith("SWIPE") for p in prims)


def test_thumbs_up_excludes_pinch():
    # Thumb extended toward a curled, pinched index must not read as THUMBS_UP.
    prims = _classify(_hand(thb=True, pinch=True))
    assert "PINCH" in prims
    assert "THUMBS_UP" not in prims


def test_stabilizer_suppresses_single_frame_flicker():
    from handos.recognizer.primitives import PrimitiveStabilizer
    s = PrimitiveStabilizer(on_frames=2, off_frames=3)
    # POINT is steady; a one-frame spurious L_SHAPE should never activate.
    seq = [{"POINT"}, {"POINT"}, {"POINT", "L_SHAPE"}, {"POINT"}, {"POINT"}]
    out = [s.update(p) for p in seq]
    assert all("POINT" in o for o in out[1:])  # POINT active after 2 frames
    assert all("L_SHAPE" not in o for o in out)  # spurious L never activates


def test_stabilizer_keeps_primitive_through_brief_dropout():
    from handos.recognizer.primitives import PrimitiveStabilizer
    s = PrimitiveStabilizer(on_frames=2, off_frames=3)
    for p in ({"POINT"}, {"POINT"}, {"POINT"}):
        s.update(p)
    # Two-frame dropout (< off_frames) keeps POINT active.
    assert "POINT" in s.update(set())
    assert "POINT" in s.update(set())
    # Third absent frame drops it.
    assert "POINT" not in s.update(set())


def test_pinch_does_not_fire_fist():
    # A loose pinch (all fingers curled + thumb on index tip) must read as PINCH,
    # not FIST, so a left click never doubles as a right click.
    prims = _classify(_hand(pinch=True))
    assert "PINCH" in prims
    assert "FIST" not in prims


def test_clear_fist_still_fires():
    # A clear fist (curled, thumb tucked to the side, NOT on the index) fires FIST.
    assert "FIST" in _classify(_hand())
