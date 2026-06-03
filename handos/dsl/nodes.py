from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TimingConstraints:
    min_hold_ms: float = 0.0
    max_hold_ms: float = math.inf
    max_sequence_gap_ms: float = 400.0


@dataclass(frozen=True)
class Match:
    sequence: tuple[str, ...]
    min_hold_ms: float = 0.0
    max_hold_ms: float = math.inf
    max_sequence_gap_ms: float = 400.0

    @property
    def timing(self) -> TimingConstraints:
        return TimingConstraints(
            self.min_hold_ms, self.max_hold_ms, self.max_sequence_gap_ms
        )


@dataclass(frozen=True)
class WhenClause:
    active_app: str | None = None


@dataclass(frozen=True)
class Action:
    type: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GestureRule:
    name: str
    mode: str
    sequence: tuple[str, ...]
    timing: TimingConstraints
    action: Action
    when: WhenClause | None = None
    hand: str = "any"
