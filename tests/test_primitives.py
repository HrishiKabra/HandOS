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
