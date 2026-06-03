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
