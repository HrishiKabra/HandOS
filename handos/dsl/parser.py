from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from lark import Lark, Transformer
from lark.exceptions import LarkError

from ..recognizer.primitives import ALL_PRIMITIVES, COMBINED_PRIMITIVES
from .nodes import Action, GestureRule, Match, WhenClause

_GRAMMAR_PATH = Path(__file__).with_name("grammar.lark")


class GestureSyntaxError(ValueError):
    """Raised when a gesture match-expression cannot be parsed."""


class _MatchTransformer(Transformer):
    def NUMBER(self, token):
        return float(token)

    def PRIMITIVE(self, token):
        return str(token)

    def window(self, children):
        if children[0] > children[1]:
            raise GestureSyntaxError(
                f"hold window min ({children[0]}) exceeds max ({children[1]})"
            )
        return ("window", children[0], children[1])

    def minimum(self, children):
        return ("minimum", children[0])

    def holdclause(self, children):
        return children[0]

    def step(self, children):
        primitive = children[0]
        hold = children[1] if len(children) > 1 else None
        return (primitive, hold)

    def sequence(self, children):
        return list(children)

    def gapclause(self, children):
        return float(children[0])

    def start(self, children):
        steps = children[0]
        gap = children[1] if len(children) > 1 else 400.0
        sequence = tuple(step[0] for step in steps)
        min_hold, max_hold = 0.0, math.inf
        terminal_hold = steps[-1][1]
        if terminal_hold is not None:
            if terminal_hold[0] == "window":
                min_hold, max_hold = terminal_hold[1], terminal_hold[2]
            else:
                min_hold = terminal_hold[1]
        return Match(
            sequence=sequence,
            min_hold_ms=min_hold,
            max_hold_ms=max_hold,
            max_sequence_gap_ms=gap,
        )


_parser = Lark(
    _GRAMMAR_PATH.read_text(encoding="utf-8"),
    parser="lalr",
    transformer=_MatchTransformer(),
)


def parse_match_expression(expression: str) -> Match:
    try:
        return _parser.parse(expression)
    except LarkError as exc:
        raise GestureSyntaxError(f"invalid gesture expression: {expression!r}") from exc


KNOWN_ACTIONS = frozenset(
    {"cursor_control", "scroll_control", "click", "drag_start",
     "key_combo", "shell", "switch_mode"}
)

KNOWN_HANDS = frozenset({"left", "right", "any", "both"})


@dataclass(frozen=True)
class ParsedConfig:
    default_mode: str
    modes: tuple[str, ...]
    rules: tuple[GestureRule, ...]
    settings: dict


def parse_config(document) -> ParsedConfig:
    if not isinstance(document, dict):
        raise GestureSyntaxError("config root must be a mapping")
    modes_doc = document.get("modes")
    if not isinstance(modes_doc, dict) or not modes_doc:
        raise GestureSyntaxError("config must define a non-empty 'modes' mapping")
    mode_names = tuple(modes_doc.keys())
    settings = document.get("settings") or {}
    default_mode = settings.get("default_mode", mode_names[0])
    if default_mode not in mode_names:
        raise GestureSyntaxError(f"unknown default_mode: {default_mode}")

    rules: list[GestureRule] = []
    for mode, raw_rules in modes_doc.items():
        if not isinstance(raw_rules, list):
            raise GestureSyntaxError(f"mode {mode!r} must be a list of rules")
        for index, raw in enumerate(raw_rules):
            rules.append(_build_rule(raw, mode, index, mode_names))
    return ParsedConfig(default_mode, mode_names, tuple(rules), dict(settings))


def _build_rule(raw, mode, index, mode_names) -> GestureRule:
    if not isinstance(raw, dict) or "match" not in raw or "action" not in raw:
        raise GestureSyntaxError(f"{mode}[{index}] needs 'match' and 'action'")
    match = parse_match_expression(str(raw["match"]))
    hand = str(raw.get("hand", "any")).lower()
    if hand not in KNOWN_HANDS:
        raise GestureSyntaxError(f"{mode}[{index}].hand must be one of {sorted(KNOWN_HANDS)}")
    allowed = set(COMBINED_PRIMITIVES) if hand == "both" else set(ALL_PRIMITIVES)
    unknown = [p for p in match.sequence if p not in allowed]
    if unknown:
        kind = "combined" if hand == "both" else "single-hand"
        raise GestureSyntaxError(
            f"{mode}[{index}] uses non-{kind} primitive(s): {unknown}"
        )
    action = _build_action(raw["action"], mode, index, mode_names)
    when = None
    if "when" in raw:
        active_app = (raw["when"] or {}).get("active_app")
        when = WhenClause(active_app=active_app)
    name = raw.get("name", f"{mode}[{index}]:{raw['match']}")
    return GestureRule(
        name=name,
        mode=mode,
        sequence=match.sequence,
        timing=match.timing,
        action=action,
        when=when,
        hand=hand,
    )


def _build_action(raw, mode, index, mode_names) -> Action:
    if not isinstance(raw, dict) or "type" not in raw:
        raise GestureSyntaxError(f"{mode}[{index}].action needs a 'type'")
    atype = str(raw["type"])
    if atype not in KNOWN_ACTIONS:
        raise GestureSyntaxError(f"unknown action type: {atype}")
    params = {k: v for k, v in raw.items() if k != "type"}
    if atype == "switch_mode":
        target = params.get("target")
        if target not in mode_names:
            raise GestureSyntaxError(f"switch_mode target not a known mode: {target}")
    if atype == "key_combo" and not params.get("keys"):
        raise GestureSyntaxError(f"{mode}[{index}] key_combo needs 'keys'")
    if atype == "shell" and not params.get("command"):
        raise GestureSyntaxError(f"{mode}[{index}] shell needs 'command'")
    return Action(type=atype, params=params)
