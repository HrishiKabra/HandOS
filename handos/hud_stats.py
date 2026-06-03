from __future__ import annotations

import threading
import time

from rich.live import Live
from rich.panel import Panel
from rich.table import Table

from .constants import DEFAULT_HUD_FPS


def render_stats(snapshot) -> Panel:
    table = Table.grid(padding=(0, 2))
    table.add_column(justify="right", style="bold cyan")
    table.add_column()
    gesture = ", ".join(snapshot.primitives) if snapshot.primitives else "-"
    residual = float(snapshot.extras.get("residual_px", 0.0))
    table.add_row("Mode", str(snapshot.mode))
    table.add_row("Gesture", gesture)
    table.add_row("Last action", snapshot.last_action or "-")
    table.add_row("Control", snapshot.control or "-")
    table.add_row("Tracking", str(snapshot.tracking_state))
    table.add_row("FPS", f"{snapshot.fps:.0f}")
    table.add_row("Kalman jitter", f"{residual:.1f} px")
    return Panel(table, title="HandOS", border_style="green")


class StatsHUD:
    """Thread-3 Rich stats HUD. update() is called from the inference thread;
    run() renders the latest snapshot on its own thread at ~5fps."""

    def __init__(self, fps: int = DEFAULT_HUD_FPS) -> None:
        self.fps = int(fps)
        self._latest = None
        self._lock = threading.Lock()
        self._stop = threading.Event()

    @property
    def latest(self):
        with self._lock:
            return self._latest

    def update(self, snapshot) -> None:
        with self._lock:
            self._latest = snapshot

    def render(self):
        snap = self.latest
        if snap is None:
            return Panel("waiting for hand...", title="HandOS", border_style="green")
        return render_stats(snap)

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        period = 1.0 / max(self.fps, 1)
        with Live(self.render(), refresh_per_second=self.fps, transient=True) as live:
            while not self._stop.is_set():
                live.update(self.render())
                time.sleep(period)


__all__ = ["StatsHUD", "render_stats"]
