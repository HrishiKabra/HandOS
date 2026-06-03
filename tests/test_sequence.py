from __future__ import annotations

import math

from handos.dsl.nodes import GestureRule, TimingConstraints, Action
from handos.recognizer.sequence import SequenceMatcher

INF = math.inf


def _rule(name, seq, min_hold=0.0, max_hold=INF, gap=400.0):
    return GestureRule(
        name=name, mode="default", sequence=tuple(seq),
        timing=TimingConstraints(min_hold, max_hold, gap),
        action=Action("click"),
    )


def _run(rules, frames):
    m = SequenceMatcher(rules)
    fired = []
    for prims, t in frames:
        fired += [(r.name, t) for r in m.update(set(prims), t)]
    return fired


def test_pinch_within_max_hold_matches():
    a = _rule("click", ["PINCH"], min_hold=0.0, max_hold=300.0)
    fired = _run([a], [(set(), 0), ({"PINCH"}, 10), ({"PINCH"}, 210), (set(), 215)])
    assert ("click", 215) in fired


def test_pinch_exceeding_max_hold_does_not_match():
    a = _rule("click", ["PINCH"], min_hold=0.0, max_hold=300.0)
    fired = _run([a], [(set(), 0), ({"PINCH"}, 10), ({"PINCH"}, 410), (set(), 415)])
    assert fired == []


def test_sequence_within_gap_matches():
    c = _rule("ctrlright", ["FIST", "SWIPE_RIGHT"], gap=400.0)
    fired = _run([c], [(set(), 0), ({"FIST"}, 10), (set(), 60),
                       ({"SWIPE_RIGHT"}, 310), (set(), 360)])
    assert any(name == "ctrlright" for name, _ in fired)


def test_sequence_exceeding_gap_does_not_match():
    c = _rule("ctrlright", ["FIST", "SWIPE_RIGHT"], gap=400.0)
    fired = _run([c], [(set(), 0), ({"FIST"}, 10), (set(), 60),
                       ({"SWIPE_RIGHT"}, 610), (set(), 660)])
    assert fired == []


def test_greedy_single_primitive_waits_for_gap_when_extendable():
    a = _rule("pinch_only", ["PINCH"], min_hold=0.0, max_hold=INF, gap=400.0)
    b = _rule("pinch_swipe", ["PINCH", "SWIPE_RIGHT"], gap=400.0)
    m = SequenceMatcher([a, b])
    # Through t=310 (within gap of rise@10), pinch_only must NOT fire.
    for prims, t in [(set(), 0), ({"PINCH"}, 10), ({"PINCH"}, 210), ({"PINCH"}, 310)]:
        assert m.update(set(prims), t) == []
    # After the gap elapses, pinch_only fires.
    fired = m.update({"PINCH"}, 460)
    assert [r.name for r in fired] == ["pinch_only"]
