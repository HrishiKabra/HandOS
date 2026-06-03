from __future__ import annotations

import io

from rich.console import Console

from handos.engine import Snapshot
from handos.hud_stats import StatsHUD, render_stats


def _snap(mode="default", primitives=("POINT",), state="TRACKING", fps=29.0):
    return Snapshot(
        landmarks=[object()] * 21, prediction=(1.0, 2.0), primitives=primitives,
        last_action="cursor_control", mode=mode, control="cursor",
        tracking_state=state, fps=fps,
        extras={"residual_px": 2.5, "screen_w": 1440, "screen_h": 900},
    )


def _render_to_str(renderable):
    console = Console(file=io.StringIO(), width=80, force_terminal=False)
    console.print(renderable)
    return console.file.getvalue()


def test_render_stats_includes_key_fields():
    out = _render_to_str(render_stats(_snap()))
    assert "default" in out
    assert "POINT" in out
    assert "TRACKING" in out
    assert "29" in out          # fps
    assert "2.5" in out         # jitter residual_px


def test_render_stats_handles_empty_primitives():
    out = _render_to_str(render_stats(_snap(primitives=())))
    assert "default" in out     # does not raise on empty gesture


def test_stats_hud_stores_latest_snapshot():
    hud = StatsHUD()
    assert hud.latest is None
    a = _snap(mode="default")
    b = _snap(mode="scroll_mode")
    hud.update(a)
    hud.update(b)
    assert hud.latest is b       # keeps only the most recent


def test_stats_hud_render_once_returns_output():
    hud = StatsHUD()
    hud.update(_snap())
    out = _render_to_str(hud.render())   # render() returns the current renderable
    assert "default" in out
