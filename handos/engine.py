from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from .constants import (
    DEFAULT_COAST_FRAMES,
    DEFAULT_CURSOR_SMOOTHING,
    DEFAULT_DEADZONE_PX,
    DEFAULT_ONEEURO_BETA,
    DEFAULT_ONEEURO_MIN_CUTOFF,
)
from .telemetry import Trace
from .cursor import CursorTracker
from .dsl.dispatcher import ActionDispatcher
from .dsl.parser import ParsedConfig
from .hid.macos import ScrollMomentum
from .recognizer.primitives import (
    INDEX_TIP,
    PrimitiveRecognizer,
    PrimitiveStabilizer,
)
from .recognizer.sequence import SequenceMatcher
from .tracking import TrackingState


@dataclass
class Snapshot:
    landmarks: Any | None
    prediction: tuple[float, float] | None
    primitives: tuple[str, ...]
    last_action: str | None
    mode: str
    control: str | None
    tracking_state: str
    fps: float = 0.0
    extras: dict = field(default_factory=dict)


class InferenceEngine:
    """Runs one frame: tracking -> recognize -> match -> dispatch -> drive HID."""

    def __init__(
        self,
        config: ParsedConfig,
        dispatcher: ActionDispatcher,
        hid,
        *,
        screen_size,
        matrix=None,
        coast_frames: int = DEFAULT_COAST_FRAMES,
        scroll_scale: float = 600.0,
        telemetry=None,
        clock=time.perf_counter,
        cursor_settings: dict | None = None,
    ) -> None:
        self.dispatcher = dispatcher
        self.hid = hid
        self.scroll_scale = float(scroll_scale)
        self._rules_by_mode: dict[str, list] = {}
        for rule in config.rules:
            self._rules_by_mode.setdefault(rule.mode, []).append(rule)
        self.recognizer = PrimitiveRecognizer()
        self.stabilizer = PrimitiveStabilizer()
        cs = cursor_settings or {}
        self.cursor = CursorTracker(
            hid, matrix, screen_size=screen_size,
            smoothing=cs.get("smoothing", DEFAULT_CURSOR_SMOOTHING),
            min_cutoff=float(cs.get("min_cutoff", DEFAULT_ONEEURO_MIN_CUTOFF)),
            beta=float(cs.get("beta", DEFAULT_ONEEURO_BETA)),
            deadzone_px=float(cs.get("deadzone_px", DEFAULT_DEADZONE_PX)),
        )
        self.momentum = ScrollMomentum(hid)
        self.tracking = TrackingState(coast_frames=coast_frames)
        self._mode = dispatcher.current_mode
        self.matcher = SequenceMatcher(self._rules_by_mode.get(self._mode, []))
        self._last_t: float | None = None
        self._last_action: str | None = None
        self._last_scroll_y: float | None = None
        self.telemetry = telemetry
        self.clock = clock

    def process(self, landmarks, timestamp_s: float) -> Snapshot:
        dt = (timestamp_s - self._last_t) if self._last_t is not None else 1 / 30.0
        if dt <= 0:
            dt = 1 / 30.0
        self._last_t = timestamp_s
        t_ms = timestamp_s * 1000.0

        present = landmarks is not None
        state = self.tracking.update(present=present)

        if not present:
            if state == "LOST":
                self.dispatcher.release_drag()
                self.matcher.reset()
                self.recognizer.reset()
                self.stabilizer.reset()
                self.cursor.reset()
                self._last_scroll_y = None
            self.momentum.tick(dt)
            return self._snapshot(None, None, set())

        primitives = self.stabilizer.update(self.recognizer.detect(landmarks, t_ms))
        for rule in self.matcher.update(primitives, t_ms):
            if self.dispatcher.dispatch(rule):
                self._last_action = rule.action.type
                self._emit_trace(rule, timestamp_s)
        self._sync_mode(primitives)

        control = self.dispatcher.control
        prediction = None
        if control in ("cursor", "drag"):
            self.momentum.stop()
            self._last_scroll_y = None
            prediction = self.cursor.update(
                landmarks, dt, dragging=(control == "drag")
            )
        elif control == "scroll":
            self._drive_scroll(landmarks, dt)
        else:
            self.momentum.tick(dt)

        return self._snapshot(landmarks, prediction, primitives)

    def _sync_mode(self, held_primitives=None) -> None:
        if self.dispatcher.current_mode != self._mode:
            self._mode = self.dispatcher.current_mode
            self.matcher = SequenceMatcher(self._rules_by_mode.get(self._mode, []))
            self.matcher.reset()
            self.cursor.reset()
            # The gesture that triggered the switch is usually still held; prime
            # the new matcher so it must be released before re-firing.
            if held_primitives:
                self.matcher.prime(held_primitives)

    def _emit_trace(self, rule, frame_ts: float) -> None:
        if self.telemetry is None:
            return
        latency_ms = max(0.0, (self.clock() - frame_ts) * 1000.0)
        self.telemetry.record(
            Trace(
                gesture=rule.sequence[-1] if rule.sequence else "",
                confidence=1.0,  # geometry; Stage-2 classifier sets real softmax
                kalman_lag_ms=self.cursor.last_residual_px,
                action_fired=rule.action.type,
                dispatch_latency_ms=latency_ms,
                timestamp=frame_ts,
            )
        )

    def _drive_scroll(self, landmarks, dt: float) -> None:
        tip = landmarks[INDEX_TIP]
        y = float(tip.y if hasattr(tip, "y") else tip[1])
        if self._last_scroll_y is None:
            self._last_scroll_y = y
            return
        dy = (self._last_scroll_y - y) * self.scroll_scale  # up-hand -> scroll up
        self._last_scroll_y = y
        self.hid.scroll(0.0, dy)
        self.momentum.start(0.0, dy / dt * (1 / 30.0))  # carry velocity for release

    def _snapshot(self, landmarks, prediction, primitives) -> Snapshot:
        return Snapshot(
            landmarks=landmarks,
            prediction=prediction,
            primitives=tuple(sorted(primitives)),
            last_action=self._last_action,
            mode=self.dispatcher.current_mode,
            control=self.dispatcher.control,
            tracking_state=self.tracking.state,
            # Screen size lets the overlay map the screen-space prediction back
            # into camera-frame pixels for the Kalman prediction dot.
            extras={
                "screen_w": self.cursor.screen_size[0],
                "screen_h": self.cursor.screen_size[1],
                "residual_px": self.cursor.last_residual_px,
            },
        )


__all__ = ["InferenceEngine", "Snapshot"]
