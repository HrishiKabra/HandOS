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
from .cursor import CursorTracker
from .hid.macos import ScrollMomentum
from .recognizer.primitives import INDEX_TIP, PrimitiveRecognizer, PrimitiveStabilizer
from .recognizer.twohand import TwoHandRecognizer
from .recognizer.sequence import SequenceMatcher
from .telemetry import Trace
from .tracking import TrackingState

_CONTROL_ACTIONS = {"cursor_control", "scroll_control"}
_HANDS = ("right", "left")


@dataclass
class Snapshot:
    landmarks: Any | None
    prediction: tuple[float, float] | None
    primitives: tuple[str, ...]
    last_action: str | None
    mode: str
    control: str | None
    tracking_state: str
    hands: list = field(default_factory=list)
    fps: float = 0.0
    extras: dict = field(default_factory=dict)


@dataclass
class _HandState:
    recognizer: PrimitiveRecognizer
    stabilizer: PrimitiveStabilizer
    matcher: SequenceMatcher
    tracking: TrackingState
    control: str | None = None
    dragging: bool = False
    drag_button: str | None = None
    drag_primitive: str | None = None
    last_prims: set = field(default_factory=set)
    last_landmarks: Any | None = None


class MultiHandEngine:
    """Per-hand recognition + simultaneous actions; one OS cursor arbitrated to a
    dominant hand. Continuous controls (cursor/scroll) derive from held pose;
    discrete actions (click/drag/key/...) fire through each hand's matcher."""

    def __init__(
        self,
        config,
        dispatcher,
        hid,
        *,
        screen_size,
        matrix=None,
        coast_frames: int = DEFAULT_COAST_FRAMES,
        scroll_scale: float = 600.0,
        cursor_hand: str = "right",
        cursor_settings: dict | None = None,
        telemetry=None,
        clock=time.perf_counter,
    ) -> None:
        self.dispatcher = dispatcher
        self.hid = hid
        self.rules = list(config.rules)
        self.scroll_scale = float(scroll_scale)
        self.cursor_hand = cursor_hand if cursor_hand in _HANDS else "right"
        self.telemetry = telemetry
        self.clock = clock
        self._mode = dispatcher.current_mode
        cs = cursor_settings or {}
        self.cursor = CursorTracker(
            hid, matrix, screen_size=screen_size,
            smoothing=cs.get("smoothing", DEFAULT_CURSOR_SMOOTHING),
            min_cutoff=float(cs.get("min_cutoff", DEFAULT_ONEEURO_MIN_CUTOFF)),
            beta=float(cs.get("beta", DEFAULT_ONEEURO_BETA)),
            deadzone_px=float(cs.get("deadzone_px", DEFAULT_DEADZONE_PX)),
        )
        self.momentum = ScrollMomentum(hid)
        self._coast_frames = coast_frames
        self._states: dict[str, _HandState] = {h: self._new_state(h) for h in _HANDS}
        self.twohand = TwoHandRecognizer()
        self._cursor_owner: str | None = None
        self._scroll_y: dict[str, float | None] = {h: None for h in _HANDS}
        self._last_t: float | None = None
        self._last_action: str | None = None

    # --- rule selection -------------------------------------------------
    def _rules_for(self, hand: str) -> list:
        return [
            r for r in self.rules
            if r.mode == self._mode and r.hand in ("any", hand)
        ]

    def _discrete_rules(self, hand: str) -> list:
        return [r for r in self._rules_for(hand) if r.action.type not in _CONTROL_ACTIONS]

    def _control_primitives(self, hand: str, action_type: str) -> set:
        return {
            r.sequence[-1] for r in self._rules_for(hand)
            if r.action.type == action_type
        }

    def _combined_rules(self) -> dict:
        out: dict[str, list] = {}
        for r in self.rules:
            if r.mode == self._mode and r.hand == "both" and r.sequence:
                out.setdefault(r.sequence[-1], []).append(r)
        return out

    def _new_state(self, hand: str) -> _HandState:
        return _HandState(
            PrimitiveRecognizer(), PrimitiveStabilizer(),
            SequenceMatcher(self._discrete_rules(hand)),
            TrackingState(coast_frames=self._coast_frames),
        )

    def _sync_mode(self) -> None:
        if self.dispatcher.current_mode != self._mode:
            self._mode = self.dispatcher.current_mode
            for hand, st in self._states.items():
                st.matcher = SequenceMatcher(self._discrete_rules(hand))
                st.matcher.reset()
                st.matcher.prime(st.last_prims)

    # --- main loop ------------------------------------------------------
    def process(self, hands, timestamp_s: float) -> Snapshot:
        dt = (timestamp_s - self._last_t) if self._last_t is not None else 1 / 30.0
        if dt <= 0:
            dt = 1 / 30.0
        self._last_t = timestamp_s
        t_ms = timestamp_s * 1000.0

        present = {hf.handedness: hf for hf in hands}
        for hand in _HANDS:
            self._process_hand(hand, present.get(hand), t_ms, timestamp_s)
            self._sync_mode()  # a switch_mode this hand may have triggered

        if "left" in present and "right" in present:
            events = self.twohand.update(
                present["left"].landmarks, present["right"].landmarks
            )
            combined = self._combined_rules()
            for event in events:
                for rule in combined.get(event, []):
                    self.dispatcher.dispatch(rule)
                    self._last_action = rule.action.type
        else:
            self.twohand.reset()

        self._arbitrate(present, dt)
        return self._snapshot(present)

    def _process_hand(self, hand, hf, t_ms, frame_ts) -> None:
        st = self._states[hand]
        present = hf is not None
        state = st.tracking.update(present=present)
        if not present:
            if state == "LOST":
                self._release_drag(st)
                st.control = None
                st.matcher.reset()
                st.recognizer.reset()
                st.stabilizer.reset()
                st.last_landmarks = None
                self._scroll_y[hand] = None
            return

        st.last_landmarks = hf.landmarks
        prims = st.stabilizer.update(st.recognizer.detect(hf.landmarks, t_ms))
        st.last_prims = prims
        for rule in st.matcher.update(prims, t_ms):
            directive = self.dispatcher.dispatch(rule)
            if directive == "drag" and not st.dragging:
                st.dragging = True
                st.drag_button = rule.action.params.get("button", "left")
                st.drag_primitive = rule.sequence[-1] if rule.sequence else None
                self.hid.click(st.drag_button, True)
            if directive is None:
                self._emit_trace(rule, frame_ts)

        # derive continuous control from the held pose
        if st.dragging:
            if st.drag_primitive in prims:
                st.control = "drag"
            else:
                self._release_drag(st)
        if not st.dragging:
            if prims & self._control_primitives(hand, "cursor_control"):
                st.control = "cursor"
            elif prims & self._control_primitives(hand, "scroll_control"):
                st.control = "scroll"
            else:
                st.control = None

    def _release_drag(self, st) -> None:
        if st.dragging and st.drag_button is not None:
            self.hid.click(st.drag_button, False)
        st.dragging = False
        st.drag_button = None
        st.drag_primitive = None
        if st.control == "drag":
            st.control = None

    def _arbitrate(self, present, dt) -> None:
        order = (self.cursor_hand, "left" if self.cursor_hand == "right" else "right")
        owner = None
        for hand in order:
            st = self._states[hand]
            if hand in present and st.control in ("cursor", "drag"):
                owner = hand
                break
        if owner != self._cursor_owner:
            self.cursor.reset()
            self._cursor_owner = owner
        if owner is not None:
            st = self._states[owner]
            self.cursor.update(
                present[owner].landmarks, dt, dragging=(st.control == "drag")
            )

        scrolled = False
        for hand in order:
            st = self._states[hand]
            if hand in present and st.control == "scroll" and hand != owner:
                self._drive_scroll(hand, present[hand].landmarks, dt)
                scrolled = True
                break
        if scrolled:
            self.momentum.stop()
        else:
            self.momentum.tick(dt)

    def _drive_scroll(self, hand, landmarks, dt) -> None:
        tip = landmarks[INDEX_TIP]
        y = float(tip.y if hasattr(tip, "y") else tip[1])
        prev = self._scroll_y[hand]
        self._scroll_y[hand] = y
        if prev is None:
            return
        self.hid.scroll(0.0, (prev - y) * self.scroll_scale)

    def _emit_trace(self, rule, frame_ts) -> None:
        if self.telemetry is None:
            return
        latency_ms = max(0.0, (self.clock() - frame_ts) * 1000.0)
        self.telemetry.record(Trace(
            gesture=rule.sequence[-1] if rule.sequence else "",
            confidence=1.0,
            kalman_lag_ms=self.cursor.last_residual_px,
            action_fired=rule.action.type,
            dispatch_latency_ms=latency_ms,
            timestamp=frame_ts,
        ))
        self._last_action = rule.action.type

    def _snapshot(self, present) -> Snapshot:
        owner = self._cursor_owner
        primary = self._states.get(owner) if owner else None
        if primary is None:
            for hand in _HANDS:
                if hand in present:
                    primary = self._states[hand]
                    break
        hands_view = [
            {
                "handedness": hand,
                "landmarks": self._states[hand].last_landmarks,
                "primitives": tuple(sorted(self._states[hand].last_prims)),
                "control": self._states[hand].control,
            }
            for hand in _HANDS if hand in present
        ]
        return Snapshot(
            landmarks=primary.last_landmarks if primary else None,
            prediction=None,
            primitives=tuple(sorted(primary.last_prims)) if primary else (),
            last_action=self._last_action,
            mode=self._mode,
            control=primary.control if primary else None,
            tracking_state=primary.tracking.state if primary else "LOST",
            hands=hands_view,
            extras={
                "screen_w": self.cursor.screen_size[0],
                "screen_h": self.cursor.screen_size[1],
                "residual_px": self.cursor.last_residual_px,
            },
        )


__all__ = ["MultiHandEngine", "Snapshot"]
