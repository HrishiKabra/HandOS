from __future__ import annotations

import math
from dataclasses import dataclass

INF = math.inf
_EDGE_HORIZON_MS = 5000.0


@dataclass
class _Edge:
    primitive: str
    rise: float
    fall: float | None = None


class SequenceMatcher:
    """Edge-driven greedy-with-timeout matcher.

    A rule fires when its primitive sequence appears in order with inter-step
    gaps <= max_sequence_gap_ms AND the terminal primitive's hold satisfies its
    timing window. Timing semantics for the terminal primitive:
      * bounded max_hold (tap): fires on RELEASE if hold in [min, max]
      * min>0, max=inf (hold): fires WHILE held once duration >= min
      * min=0, max=inf (instant): fires once it cannot be extended into a
        longer rule sharing this prefix and the gap window has elapsed.
    """

    def __init__(self, rules) -> None:
        self.rules = list(rules)
        self._prev: set[str] = set()
        self._edges: list[_Edge] = []
        self._fired: set[str] = set()
        self._max_gap = max(
            (r.timing.max_sequence_gap_ms for r in self.rules), default=400.0
        )

    def reset(self) -> None:
        self._prev = set()
        self._edges = []
        self._fired = set()

    def prime(self, primitives) -> None:
        """Treat the given primitives as already held (no rising edge).

        Used after a mode switch rebuilds the matcher: a gesture still held
        across the switch must be released and pressed again before it can
        fire in the new mode (prevents holding L_SHAPE from oscillating
        between modes)."""
        self._prev = set(primitives)

    def update(self, primitives: set[str], t: float) -> list:
        primitives = set(primitives)
        for p in sorted(primitives - self._prev):
            self._edges.append(_Edge(p, t))
        for p in sorted(self._prev - primitives):
            for edge in reversed(self._edges):
                if edge.primitive == p and edge.fall is None:
                    edge.fall = t
                    break
        self._prev = primitives

        horizon = t - (self._max_gap + _EDGE_HORIZON_MS)
        self._edges = [
            e for e in self._edges
            if (e.fall if e.fall is not None else e.rise) >= horizon
        ]
        # Forget fired-episode keys whose terminal edge has aged out, so the
        # same primitive can fire again on a fresh press.
        active_rises = {f"{e.rise}" for e in self._edges}
        self._fired = {k for k in self._fired if k.split("@", 1)[1] in active_rises}

        fired = []
        for rule in self.rules:
            if self._ready(rule, primitives, t):
                fired.append(rule)
        return fired

    def _align(self, rule, t):
        seq = rule.sequence
        gap = rule.timing.max_sequence_gap_ms
        idx = len(seq) - 1
        chosen = [None] * len(seq)
        last_rise = None
        for edge in reversed(self._edges):
            if idx < 0:
                break
            if edge.primitive == seq[idx]:
                if last_rise is not None and (last_rise - edge.rise) > gap:
                    return None
                chosen[idx] = edge
                last_rise = edge.rise
                idx -= 1
        return None if idx >= 0 else chosen

    def _ready(self, rule, primitives, t) -> bool:
        chosen = self._align(rule, t)
        if chosen is None:
            return False
        terminal = chosen[-1]
        tc = rule.timing
        key = f"{rule.name}@{terminal.rise}"
        if key in self._fired:
            return False

        if rule.sequence[-1] in primitives:
            held = t - terminal.rise
            if tc.max_hold_ms == INF and tc.min_hold_ms > 0:
                if held >= tc.min_hold_ms:
                    return self._commit(key)
                return False
            if tc.max_hold_ms != INF:
                return False  # bounded tap: wait for release
            if self._could_extend(rule, terminal, t):
                return False
            if (t - terminal.rise) < tc.max_sequence_gap_ms and self._has_longer_prefix(rule):
                return False
            return self._commit(key)

        held = (terminal.fall or t) - terminal.rise
        if tc.min_hold_ms <= held <= tc.max_hold_ms:
            return self._commit(key)
        return False

    def _has_longer_prefix(self, rule) -> bool:
        n = len(rule.sequence)
        return any(
            other is not rule
            and len(other.sequence) > n
            and other.sequence[:n] == rule.sequence
            for other in self.rules
        )

    def _could_extend(self, rule, terminal, t) -> bool:
        n = len(rule.sequence)
        for other in self.rules:
            if other is rule:
                continue
            if len(other.sequence) > n and other.sequence[:n] == rule.sequence:
                if (t - terminal.rise) <= other.timing.max_sequence_gap_ms:
                    return True
        return False

    def _commit(self, key) -> bool:
        self._fired.add(key)
        return True
