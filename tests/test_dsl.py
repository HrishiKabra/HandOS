from __future__ import annotations

import math

import pytest

from handos.dsl.parser import GestureSyntaxError, parse_match_expression


def test_single_primitive():
    m = parse_match_expression("POINT")
    assert m.sequence == ("POINT",)
    assert m.min_hold_ms == 0.0
    assert m.max_hold_ms == math.inf


def test_hold_window():
    m = parse_match_expression("PINCH hold 0..300ms")
    assert m.sequence == ("PINCH",)
    assert m.min_hold_ms == 0.0
    assert m.max_hold_ms == 300.0


def test_hold_minimum():
    m = parse_match_expression("PINCH hold 300ms")
    assert m.min_hold_ms == 300.0
    assert m.max_hold_ms == math.inf


def test_sequence_with_gap():
    m = parse_match_expression("FIST > SWIPE_RIGHT gap 400ms")
    assert m.sequence == ("FIST", "SWIPE_RIGHT")
    assert m.max_sequence_gap_ms == 400.0


def test_bad_expression_raises():
    with pytest.raises(GestureSyntaxError):
        parse_match_expression("PINCH foo")


from handos.dsl.parser import parse_config
from handos.dsl.nodes import GestureRule

_CONFIG = {
    "settings": {"default_mode": "default"},
    "modes": {
        "default": [
            {"match": "POINT", "action": {"type": "cursor_control"}},
            {"match": "PINCH hold 0..300ms", "action": {"type": "click", "button": "left"}},
            {
                "match": "OPEN_PALM hold 400ms",
                "when": {"active_app": "us.zoom.xos"},
                "action": {"type": "key_combo", "keys": ["cmd", "shift", "a"]},
            },
            {"match": "L_SHAPE hold 500ms", "action": {"type": "switch_mode", "target": "scroll"}},
        ],
        "scroll": [
            {"match": "POINT", "action": {"type": "scroll_control"}},
        ],
    },
}


def test_parse_config_builds_rules():
    cfg = parse_config(_CONFIG)
    assert cfg.default_mode == "default"
    assert len(cfg.rules) == 5
    assert all(isinstance(r, GestureRule) for r in cfg.rules)


def test_parse_config_when_clause():
    cfg = parse_config(_CONFIG)
    zoom = [r for r in cfg.rules if r.when and r.when.active_app == "us.zoom.xos"]
    assert len(zoom) == 1
    assert zoom[0].action.type == "key_combo"
    assert zoom[0].action.params["keys"] == ["cmd", "shift", "a"]


def test_parse_config_modes_assigned():
    cfg = parse_config(_CONFIG)
    scroll_rules = [r for r in cfg.rules if r.mode == "scroll"]
    assert len(scroll_rules) == 1
    assert scroll_rules[0].action.type == "scroll_control"


def test_parse_config_rejects_unknown_action():
    bad = {"modes": {"default": [{"match": "POINT", "action": {"type": "nope"}}]}}
    with pytest.raises(GestureSyntaxError):
        parse_config(bad)


def test_parse_config_rejects_switch_to_unknown_mode():
    bad = {
        "modes": {"default": [
            {"match": "POINT", "action": {"type": "switch_mode", "target": "ghost"}},
        ]},
    }
    with pytest.raises(GestureSyntaxError):
        parse_config(bad)


def test_inverted_hold_window_rejected():
    with pytest.raises(GestureSyntaxError):
        parse_match_expression("PINCH hold 300..100ms")


def test_unknown_primitive_in_config_rejected():
    bad = {"modes": {"default": [
        {"match": "TYPO_FOO", "action": {"type": "cursor_control"}},
    ]}}
    with pytest.raises(GestureSyntaxError):
        parse_config(bad)


def test_shell_without_command_rejected():
    bad = {"modes": {"default": [
        {"match": "OPEN_PALM", "action": {"type": "shell"}},
    ]}}
    with pytest.raises(GestureSyntaxError):
        parse_config(bad)


def test_parse_config_exposes_settings():
    cfg = parse_config({
        "settings": {"cursor": {"smoothing": "oneeuro", "beta": 0.7}},
        "modes": {"default": [
            {"match": "POINT", "action": {"type": "cursor_control"}},
        ]},
    })
    assert cfg.settings["cursor"]["smoothing"] == "oneeuro"
    assert cfg.settings["cursor"]["beta"] == 0.7


def test_parse_config_settings_defaults_to_empty():
    cfg = parse_config({"modes": {"default": [
        {"match": "POINT", "action": {"type": "cursor_control"}},
    ]}})
    assert cfg.settings == {}


def test_rule_hand_defaults_to_any():
    cfg = parse_config({"modes": {"default": [
        {"match": "POINT", "action": {"type": "cursor_control"}},
    ]}})
    assert cfg.rules[0].hand == "any"


def test_rule_hand_parsed_and_validated():
    cfg = parse_config({"modes": {"default": [
        {"match": "PINCH hold 0..300ms", "hand": "left",
         "action": {"type": "click", "button": "left"}},
    ]}})
    assert cfg.rules[0].hand == "left"


def test_rule_hand_rejects_unknown():
    with pytest.raises(GestureSyntaxError):
        parse_config({"modes": {"default": [
            {"match": "POINT", "hand": "third", "action": {"type": "cursor_control"}},
        ]}})


def test_both_hand_rule_accepts_combined_primitive():
    cfg = parse_config({"modes": {"default": [
        {"match": "ZOOM_IN", "hand": "both",
         "action": {"type": "key_combo", "keys": ["cmd", "equal"]}},
    ]}})
    assert cfg.rules[0].hand == "both"
    assert cfg.rules[0].sequence == ("ZOOM_IN",)


def test_both_hand_rule_rejects_regular_primitive():
    with pytest.raises(GestureSyntaxError):
        parse_config({"modes": {"default": [
            {"match": "POINT", "hand": "both", "action": {"type": "cursor_control"}},
        ]}})


def test_regular_rule_rejects_combined_primitive():
    with pytest.raises(GestureSyntaxError):
        parse_config({"modes": {"default": [
            {"match": "ZOOM_IN", "action": {"type": "cursor_control"}},
        ]}})
