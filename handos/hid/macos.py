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

# Carbon/HIToolbox virtual key codes for the keys the default config uses.
_MODIFIER_FLAGS = {
    "cmd": 1 << 20, "command": 1 << 20,
    "shift": 1 << 17,
    "alt": 1 << 19, "option": 1 << 19,
    "ctrl": 1 << 18, "control": 1 << 18,
}
_KEY_CODES = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7,
    "c": 8, "v": 9, "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "t": 17,
    "y": 16, "o": 31, "u": 32, "i": 34, "p": 35, "l": 37, "j": 38, "k": 40,
    "n": 45, "m": 46,
    "return": 36, "enter": 36, "tab": 48, "space": 49, "escape": 53, "esc": 53,
    "left": 123, "right": 124, "down": 125, "up": 126,
    "equal": 24, "minus": 27,
}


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

    def key_combo(self, keys) -> None:
        keys = tuple(str(k).lower() for k in keys)
        mods = [k for k in keys if k in _MODIFIER_FLAGS]
        mains = [k for k in keys if k not in _MODIFIER_FLAGS]
        for k in keys:
            if k not in _MODIFIER_FLAGS and k not in _KEY_CODES:
                raise ValueError(f"unknown key: {k}")
        if len(mains) != 1:
            raise ValueError("key_combo needs exactly one non-modifier key")
        self.events.append(("key_combo", keys))
        if self.dry_run:
            return
        Q = self._Q
        flags = 0
        for m in mods:
            flags |= _MODIFIER_FLAGS[m]
        code = _KEY_CODES[mains[0]]
        for down in (True, False):
            event = Q.CGEventCreateKeyboardEvent(None, code, down)
            Q.CGEventSetFlags(event, flags)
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
