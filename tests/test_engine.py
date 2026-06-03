from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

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


def _pinch_hand():
    pts = [_LM(0.5, 0.95) for _ in range(21)]
    pts[2] = _LM(0.42, 0.85); pts[3] = _LM(0.40, 0.82)
    pts[5] = _LM(0.50, 0.70); pts[9] = _LM(0.55, 0.70)
    pts[13] = _LM(0.60, 0.71); pts[17] = _LM(0.65, 0.73)
    for tip, pip, mcp in ((8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)):
        pts[pip] = _LM(pts[mcp].x, pts[mcp].y - 0.10)
        pts[tip] = _LM(pts[mcp].x, pts[mcp].y + 0.06)
    pts[8] = _LM(0.50, 0.76)          # curled index tip
    pts[4] = _LM(0.505, 0.765)        # thumb tip touching it -> PINCH
    return pts


def test_drag_releases_button_on_hand_loss():
    cfg = parse_config({
        "settings": {"default_mode": "default"},
        "modes": {"default": [
            {"name": "drag", "match": "PINCH hold 300ms",
             "action": {"type": "drag_start"}},
        ]},
    })
    hid = MacOSHID(dry_run=True)
    dispatcher = ActionDispatcher(hid, mode=cfg.default_mode)
    engine = InferenceEngine(cfg, dispatcher, hid, screen_size=(1000, 800))
    # Hold pinch past 300ms so drag_start fires (button down).
    for i in range(15):
        engine.process(_pinch_hand(), timestamp_s=i * 0.05)
    assert ("click", "left", True) in hid.events
    # Lose the hand beyond the coast budget -> button must be released.
    for i in range(15, 30):
        engine.process(None, timestamp_s=i * 0.05)
    assert ("click", "left", False) in hid.events


def test_scroll_control_emits_scroll_events():
    cfg = parse_config({
        "settings": {"default_mode": "default"},
        "modes": {"default": [
            {"name": "scroll", "match": "POINT", "action": {"type": "scroll_control"}},
        ]},
    })
    hid = MacOSHID(dry_run=True)
    dispatcher = ActionDispatcher(hid, mode=cfg.default_mode)
    engine = InferenceEngine(cfg, dispatcher, hid, screen_size=(1000, 800))
    for i in range(10):
        engine.process(_hand(0.5, 0.45 - 0.01 * i), timestamp_s=i / 30.0)
    assert any(e[0] == "scroll" for e in hid.events)


def _lshape_hand():
    pts = [_LM(0.5, 0.95) for _ in range(21)]
    pts[2] = _LM(0.42, 0.85); pts[3] = _LM(0.40, 0.82)
    pts[5] = _LM(0.50, 0.70); pts[9] = _LM(0.55, 0.70)
    pts[13] = _LM(0.60, 0.71); pts[17] = _LM(0.65, 0.73)
    for tip, pip, mcp in ((12, 10, 9), (16, 14, 13), (20, 18, 17)):
        pts[pip] = _LM(pts[mcp].x, pts[mcp].y - 0.10)
        pts[tip] = _LM(pts[mcp].x, pts[mcp].y + 0.06)
    pts[6] = _LM(0.50, 0.58); pts[8] = _LM(0.50, 0.40)   # index extended
    pts[4] = _LM(0.30, 0.78)                             # thumb extended
    return pts


def test_held_lshape_does_not_oscillate_modes():
    cfg = parse_config({
        "settings": {"default_mode": "default"},
        "modes": {
            "default": [{"name": "to_scroll", "match": "L_SHAPE hold 100ms",
                         "action": {"type": "switch_mode", "target": "scroll"}}],
            "scroll": [{"name": "to_default", "match": "L_SHAPE hold 100ms",
                        "action": {"type": "switch_mode", "target": "default"}}],
        },
    })
    hid = MacOSHID(dry_run=True)
    dispatcher = ActionDispatcher(hid, mode=cfg.default_mode)
    engine = InferenceEngine(cfg, dispatcher, hid, screen_size=(1000, 800))
    modes = []
    for i in range(40):  # hold L_SHAPE continuously for 2 seconds
        engine.process(_lshape_hand(), timestamp_s=i * 0.05)
        modes.append(dispatcher.current_mode)
    # It switches to scroll exactly once and stays there while held.
    assert modes[-1] == "scroll"
    assert modes.count("default") >= 1  # started in default
    switches = sum(1 for a, b in zip(modes, modes[1:]) if a != b)
    assert switches == 1  # no oscillation back and forth


def test_engine_passes_cursor_settings_to_tracker():
    cfg = parse_config({
        "settings": {"cursor": {"smoothing": "kalman", "deadzone_px": 9}},
        "modes": {"default": [
            {"name": "c", "match": "POINT", "action": {"type": "cursor_control"}},
        ]},
    })
    hid = MacOSHID(dry_run=True)
    dispatcher = ActionDispatcher(hid, mode=cfg.default_mode)
    engine = InferenceEngine(
        cfg, dispatcher, hid, screen_size=(1000, 800),
        cursor_settings=cfg.settings.get("cursor", {}),
    )
    assert engine.cursor.smoothing == "kalman"
    assert engine.cursor.deadzone_px == 9.0


def test_engine_emits_trace_on_dispatch():
    from handos.telemetry import Trace

    # Fire-on-hold rule (min hold, no release needed) avoids the debounce-release
    # and hand-lost timing subtleties.
    cfg = parse_config({
        "settings": {"default_mode": "default"},
        "modes": {"default": [
            {"name": "click", "match": "PINCH hold 100ms",
             "action": {"type": "click", "button": "left"}},
        ]},
    })
    hid = MacOSHID(dry_run=True)
    dispatcher = ActionDispatcher(hid, mode=cfg.default_mode)
    traces = []

    class _Writer:
        def record(self, trace):
            traces.append(trace)

    cur = {"frame_ts": 0.0}
    engine = InferenceEngine(
        cfg, dispatcher, hid, screen_size=(1000, 800),
        telemetry=_Writer(), clock=lambda: cur["frame_ts"] + 0.003,
    )
    # Hold pinch well past 100ms (frames at 50ms; debounce activates at frame 1).
    for i in range(8):
        cur["frame_ts"] = i * 0.05
        engine.process(_pinch_hand(), timestamp_s=i * 0.05)
    assert traces, "expected a trace on dispatch"
    assert isinstance(traces[0], Trace)
    assert traces[0].action_fired == "click"
    assert traces[0].gesture == "PINCH"
    assert traces[0].dispatch_latency_ms == pytest.approx(3.0, abs=0.5)
