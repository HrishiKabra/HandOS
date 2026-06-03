from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from handos.main import run_loop
from handos.pipeline import HandFrame


@dataclass
class _LM:
    x: float
    y: float
    z: float = 0.0


class _FakePipeline:
    """Yields a fixed number of frames then signals stop."""

    def __init__(self, frames):
        self._frames = list(frames)
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def get_frame(self):
        if not self._frames:
            raise StopIteration
        return self._frames.pop(0)


def _point_hand(ix):
    pts = [_LM(0.5, 0.95) for _ in range(21)]
    pts[2] = _LM(0.42, 0.85); pts[3] = _LM(0.40, 0.82)  # thumb MCP/IP: keep thumb curled
    pts[5] = _LM(0.5, 0.70); pts[6] = _LM(0.5, 0.58); pts[8] = _LM(ix, 0.4)
    for tip, pip, mcp in ((12, 10, 9), (16, 14, 13), (20, 18, 17)):
        pts[pip] = _LM(0.55, 0.60); pts[tip] = _LM(0.55, 0.66)
    pts[4] = _LM(0.46, 0.84)  # thumb tip not extended relative to MCP/IP
    return pts


def test_run_loop_processes_frames_and_drives_hid():
    frames = [
        (np.zeros((10, 10, 3), np.uint8), [HandFrame("right", _point_hand(0.3 + 0.02 * i))], i / 30.0)
        for i in range(20)
    ]
    pipeline = _FakePipeline(frames)
    snapshots = []
    engine, hid = run_loop(pipeline, on_snapshot=snapshots.append)
    assert pipeline.started and pipeline.stopped
    assert any(e[0] == "move" for e in hid.events)
    assert len(snapshots) == 20


def test_run_live_stops_on_stop_event():
    import threading

    from handos.main import _run_live, build_engine
    from handos.dsl.parser import parse_config

    cfg = parse_config({
        "settings": {"default_mode": "default"},
        "modes": {"default": [
            {"name": "cursor", "match": "POINT", "action": {"type": "cursor_control"}},
        ]},
    })
    engine, hid = build_engine(cfg, dry_run=True)
    frames = [
        (np.zeros((10, 10, 3), np.uint8), [HandFrame("right", _point_hand(0.3 + 0.01 * i))], i / 30.0)
        for i in range(100)
    ]
    pipeline = _FakePipeline(frames)
    stop = threading.Event()
    seen = {"n": 0}

    def on_snap(_snap):
        seen["n"] += 1
        if seen["n"] == 5:
            stop.set()  # request shutdown mid-stream

    _run_live(pipeline, engine, hid, on_snap, [None], stop_event=stop)
    assert pipeline.stopped
    assert seen["n"] == 5  # loop checked stop_event and exited promptly


def test_build_engine_attaches_telemetry_when_requested(tmp_path):
    from handos.main import build_engine
    from handos.dsl.parser import parse_config

    cfg = parse_config({
        "settings": {"default_mode": "default"},
        "modes": {"default": [
            {"name": "cursor", "match": "POINT", "action": {"type": "cursor_control"}},
        ]},
    })
    db = tmp_path / "traces.db"
    engine, hid = build_engine(cfg, dry_run=True, traces_path=db)
    assert engine.telemetry is not None
    engine.telemetry.close()


def test_snapshot_sink_fans_out_to_hud():
    from handos.main import _make_snapshot_sink
    from handos.hud_stats import StatsHUD

    hud = StatsHUD()
    sink = _make_snapshot_sink(hud=hud, overlay_queue=None, last_frame=[None])

    class _Snap:
        fps = 0.0

    snap = _Snap()
    sink(snap)
    assert hud.latest is snap


def test_snapshot_sink_without_consumers_is_noop():
    from handos.main import _make_snapshot_sink

    sink = _make_snapshot_sink(hud=None, overlay_queue=None, last_frame=[None])
    sink(object())  # must not raise
