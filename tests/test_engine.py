from __future__ import annotations

import pytest

from handos.dsl.parser import parse_config
from handos.dsl.dispatcher import ActionDispatcher
from handos.engine import MultiHandEngine
from handos.pipeline import HandFrame
from handos.hid.macos import MacOSHID


def _lm(x, y):
    return type("P", (), {"x": x, "y": y, "z": 0.0})()


def _base():
    p = [_lm(0.5, 0.95) for _ in range(21)]
    p[2] = _lm(0.42, 0.85); p[3] = _lm(0.40, 0.82)
    p[5] = _lm(0.50, 0.70); p[9] = _lm(0.55, 0.70)
    p[13] = _lm(0.60, 0.71); p[17] = _lm(0.65, 0.73)
    for t, pp, m in ((8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)):
        p[pp] = _lm(p[m].x, p[m].y - 0.10); p[t] = _lm(p[m].x, p[m].y + 0.06)
    p[4] = _lm(0.46, 0.84)
    return p


def _point(ix=0.5, iy=0.4):
    p = _base(); p[6] = _lm(0.5, 0.58); p[8] = _lm(ix, iy); return p


def _two_finger(iy=0.4):
    p = _base(); p[6] = _lm(0.5, 0.58); p[8] = _lm(0.5, iy)
    p[10] = _lm(0.55, 0.58); p[12] = _lm(0.55, iy); return p


def _pinch():
    p = _base(); p[8] = _lm(0.50, 0.76); p[4] = _lm(0.505, 0.765); return p


_CONFIG = {
    "settings": {"default_mode": "default"},
    "modes": {"default": [
        {"name": "move", "match": "POINT", "action": {"type": "cursor_control"}},
        {"name": "click", "match": "PINCH hold 0..350ms",
         "action": {"type": "click", "button": "left"}},
        {"name": "drag", "match": "PINCH hold 300ms", "action": {"type": "drag_start"}},
        {"name": "scroll", "match": "TWO_FINGER", "action": {"type": "scroll_control"}},
    ]},
}


def _engine():
    cfg = parse_config(_CONFIG)
    hid = MacOSHID(dry_run=True)
    dispatcher = ActionDispatcher(hid, mode=cfg.default_mode)
    return MultiHandEngine(cfg, dispatcher, hid, screen_size=(1000, 800)), hid


def test_single_hand_point_moves_cursor():
    engine, hid = _engine()
    for i in range(15):
        engine.process([HandFrame("right", _point(0.3 + 0.02 * i, 0.4))], i / 30)
    assert any(e[0] == "move" for e in hid.events)


def test_two_hands_move_and_click_simultaneously():
    engine, hid = _engine()
    for i in range(8):
        right = HandFrame("right", _point(0.3 + 0.02 * i, 0.4))
        left = HandFrame("left", _pinch() if i < 4 else _point(0.5, 0.4))
        engine.process([right, left], i / 30)
    assert any(e[0] == "move" for e in hid.events)
    assert ("click", "left", True) in hid.events


def test_drag_presses_and_releases():
    engine, hid = _engine()
    seq = [_pinch()] * 15 + [_point(0.5, 0.4)] * 5
    for i, h in enumerate(seq):
        engine.process([HandFrame("right", h)], i * 0.05)
    assert ("click", "left", True) in hid.events
    assert ("click", "left", False) in hid.events


def test_two_finger_scrolls():
    engine, hid = _engine()
    for i in range(10):
        engine.process([HandFrame("right", _two_finger(0.5 - 0.01 * i))], i / 30)
    assert any(e[0] == "scroll" for e in hid.events)


def test_hand_loss_releases_drag_and_marks_lost():
    engine, hid = _engine()
    for i in range(15):
        engine.process([HandFrame("right", _pinch())], i * 0.05)
    snap = None
    for i in range(15, 30):
        snap = engine.process([], i * 0.05)  # no hands
    assert ("click", "left", False) in hid.events
    assert snap is not None


def test_snapshot_reports_hands():
    engine, hid = _engine()
    snap = engine.process([HandFrame("right", _point())], 0.0)
    assert any(h["handedness"] == "right" for h in snap.hands)


def _pinched_at(cx):
    p = [_lm(cx, 0.5) for _ in range(21)]
    p[8] = _lm(cx, 0.5)
    p[4] = _lm(cx + 0.005, 0.5)
    return p


def test_two_hand_spread_fires_zoom_in():
    cfg = parse_config({"settings": {"default_mode": "default"}, "modes": {"default": [
        {"name": "zoom_in", "match": "ZOOM_IN", "hand": "both",
         "action": {"type": "key_combo", "keys": ["cmd", "equal"]}},
    ]}})
    hid = MacOSHID(dry_run=True)
    engine = MultiHandEngine(cfg, ActionDispatcher(hid, mode="default"), hid,
                             screen_size=(1000, 800))
    engine.process([HandFrame("left", _pinched_at(0.4)),
                    HandFrame("right", _pinched_at(0.5))], 0.0)        # reference
    engine.process([HandFrame("left", _pinched_at(0.35)),
                    HandFrame("right", _pinched_at(0.65))], 1 / 30)    # spread apart
    assert ("key_combo", ("cmd", "equal")) in hid.events
