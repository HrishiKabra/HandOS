from __future__ import annotations

import math

from .base import AbstractHID
from ..constants import (
    DEFAULT_MOMENTUM_DECAY,
    DEFAULT_MOMENTUM_DURATION_S,
    DEFAULT_MOMENTUM_MIN_SPEED,
    DEFAULT_SCREEN_SIZE,
    MODEL_DT_REFERENCE,
)

_MOUSE_BUTTONS = {"left", "right", "middle"}


def get_main_display_size() -> tuple[float, float]:
    """Main display size in logical points; falls back to a default headless."""
    try:
        import Quartz  # type: ignore[import-not-found]
    except ImportError:
        return (float(DEFAULT_SCREEN_SIZE[0]), float(DEFAULT_SCREEN_SIZE[1]))
    bounds = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
    return (float(bounds.size.width), float(bounds.size.height))


class MacOSHID(AbstractHID):
    """Quartz CGEvent input injection. dry_run records calls for tests."""

    def __init__(self, *, dry_run: bool = False) -> None:
        self.dry_run = dry_run
        self.events: list[tuple] = []
        self._buttons: set[str] = set()
        self._Q = None
        if not dry_run:
            import Quartz  # type: ignore[import-not-found]

            self._Q = Quartz

    def move(self, x: float, y: float, *, dragging: bool = False) -> None:
        self.events.append(("move", float(x), float(y), bool(dragging)))
        if self.dry_run:
            return
        Q = self._Q
        etype = Q.kCGEventLeftMouseDragged if dragging else Q.kCGEventMouseMoved
        event = Q.CGEventCreateMouseEvent(
            None, etype, (float(x), float(y)), Q.kCGMouseButtonLeft
        )
        Q.CGEventPost(Q.kCGHIDEventTap, event)

    def click(self, button: str, down: bool) -> None:
        button = str(button).lower()
        if button not in _MOUSE_BUTTONS:
            raise ValueError("button must be left, right, or middle")
        self.events.append(("click", button, bool(down)))
        if down:
            self._buttons.add(button)
        else:
            self._buttons.discard(button)
        if self.dry_run:
            return
        Q = self._Q
        etype, cg_button = self._click_event(Q, button, down)
        pos = self._current_position(Q)
        event = Q.CGEventCreateMouseEvent(None, etype, pos, cg_button)
        Q.CGEventPost(Q.kCGHIDEventTap, event)

    def scroll(self, dx: float, dy: float) -> None:
        self.events.append(("scroll", float(dx), float(dy)))
        if self.dry_run:
            return
        Q = self._Q
        event = Q.CGEventCreateScrollWheelEvent(
            None, Q.kCGScrollEventUnitPixel, 2, int(round(dy)), int(round(dx))
        )
        Q.CGEventPost(Q.kCGHIDEventTap, event)

    @staticmethod
    def _click_event(Q, button: str, down: bool):
        table = {
            "left": (Q.kCGEventLeftMouseDown, Q.kCGEventLeftMouseUp, Q.kCGMouseButtonLeft),
            "right": (Q.kCGEventRightMouseDown, Q.kCGEventRightMouseUp, Q.kCGMouseButtonRight),
            "middle": (Q.kCGEventOtherMouseDown, Q.kCGEventOtherMouseUp, Q.kCGMouseButtonCenter),
        }
        down_type, up_type, cg_button = table[button]
        return (down_type if down else up_type), cg_button

    @staticmethod
    def _current_position(Q):
        state = Q.CGEventCreate(None)
        return Q.CGEventGetLocation(state)


class ScrollMomentum:
    """Stateful, dt-normalized scroll momentum. Ticked by the inference loop."""

    def __init__(
        self,
        hid: AbstractHID,
        *,
        decay: float = DEFAULT_MOMENTUM_DECAY,
        min_speed: float = DEFAULT_MOMENTUM_MIN_SPEED,
        duration_s: float = DEFAULT_MOMENTUM_DURATION_S,
    ) -> None:
        self.hid = hid
        self.decay = float(decay)
        self.min_speed = float(min_speed)
        self.duration_s = float(duration_s)
        self._vx = 0.0
        self._vy = 0.0
        self._elapsed = 0.0
        self.active = False

    def start(self, vx: float, vy: float) -> None:
        self._vx = float(vx)
        self._vy = float(vy)
        self._elapsed = 0.0
        self.active = math.hypot(self._vx, self._vy) >= self.min_speed

    def stop(self) -> None:
        self.active = False

    def tick(self, dt: float) -> None:
        if not self.active:
            return
        self._elapsed += dt
        if self._elapsed > self.duration_s:
            self.active = False
            return
        emit_scale = dt / MODEL_DT_REFERENCE
        self.hid.scroll(self._vx * emit_scale, self._vy * emit_scale)
        factor = self.decay ** (dt / MODEL_DT_REFERENCE)
        self._vx *= factor
        self._vy *= factor
        if math.hypot(self._vx, self._vy) < self.min_speed:
            self.active = False


__all__ = ["MacOSHID", "ScrollMomentum", "get_main_display_size"]
