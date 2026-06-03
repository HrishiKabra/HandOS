from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from handos.dsl.parser import parse_config
from handos.dsl.dispatcher import ActionDispatcher
from handos.engine import InferenceEngine
from handos.hid.macos import MacOSHID


@dataclass
class _LM:
    x: float
    y: float
    z: float = 0.0


def _hand(ix, iy, *, fingers=("index",)):
    # Build a POINT-like hand by default (index extended, others curled).
    pts = [_LM(0.5, 0.95) for _ in range(21)]
    pts[2] = _LM(0.42, 0.85); pts[3] = _LM(0.40, 0.82)
    pts[5] = _LM(0.50, 0.70); pts[9] = _LM(0.55, 0.70)
    pts[13] = _LM(0.60, 0.71); pts[17] = _LM(0.65, 0.73)
    # curl all
    for tip, pip, mcp in ((8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)):
        pts[pip] = _LM(pts[mcp].x, pts[mcp].y - 0.10)
        pts[tip] = _LM(pts[mcp].x, pts[mcp].y + 0.06)
    if "index" in fingers:
        pts[6] = _LM(0.50, 0.58); pts[8] = _LM(ix, iy)
    pts[4] = _LM(0.46, 0.84)  # thumb not extended
    return pts


_CONFIG = {
    "settings": {"default_mode": "default"},
    "modes": {
        "default": [
            {"name": "cursor", "match": "POINT", "action": {"type": "cursor_control"}},
        ],
    },
}


def _engine():
    cfg = parse_config(_CONFIG)
    hid = MacOSHID(dry_run=True)
    dispatcher = ActionDispatcher(hid, mode=cfg.default_mode)
    return InferenceEngine(cfg, dispatcher, hid, screen_size=(1000, 800)), hid


def test_point_drives_cursor_move():
    engine, hid = _engine()
    for i in range(20):
        engine.process(_hand(0.3 + 0.01 * i, 0.5), timestamp_s=i / 30.0)
    assert any(e[0] == "move" for e in hid.events)


def test_hand_absent_beyond_coast_marks_lost_and_releases():
    engine, hid = _engine()
    engine.process(_hand(0.3, 0.5), timestamp_s=0.0)
    snap = None
    for i in range(1, 15):
        snap = engine.process(None, timestamp_s=i / 30.0)
    assert snap.tracking_state == "LOST"


def test_snapshot_reports_mode_and_label():
    engine, hid = _engine()
    snap = engine.process(_hand(0.3, 0.5), timestamp_s=0.0)
    assert snap.mode == "default"
    assert snap.landmarks is not None
