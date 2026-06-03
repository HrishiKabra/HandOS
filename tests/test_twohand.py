from __future__ import annotations

from handos.recognizer.twohand import TwoHandRecognizer


def _lm(x, y):
    return type("P", (), {"x": x, "y": y, "z": 0.0})()


def _pinched_hand_at(cx):
    # A pinched hand (thumb tip touching index tip) centered near x=cx.
    p = [_lm(cx, 0.5) for _ in range(21)]
    p[8] = _lm(cx, 0.5)        # index tip
    p[4] = _lm(cx + 0.005, 0.5)  # thumb tip ~ on index tip => pinched
    return p


def _open_hand_at(cx):
    p = [_lm(cx, 0.5) for _ in range(21)]
    p[8] = _lm(cx, 0.2)        # index extended away
    p[4] = _lm(cx - 0.2, 0.5)  # thumb far from index => not pinched
    return p


def test_spreading_pinched_hands_emits_zoom_in():
    r = TwoHandRecognizer(step=0.04)
    left = _pinched_hand_at(0.4)
    r.update(left, _pinched_hand_at(0.5))      # establish reference
    events = r.update(left, _pinched_hand_at(0.62))  # right moved +0.12 apart
    assert events.count("ZOOM_IN") >= 2
    assert "ZOOM_OUT" not in events


def test_closing_pinched_hands_emits_zoom_out():
    r = TwoHandRecognizer(step=0.04)
    r.update(_pinched_hand_at(0.3), _pinched_hand_at(0.7))
    events = r.update(_pinched_hand_at(0.45), _pinched_hand_at(0.55))
    assert events.count("ZOOM_OUT") >= 2


def test_no_events_when_not_both_pinched():
    r = TwoHandRecognizer(step=0.04)
    r.update(_pinched_hand_at(0.4), _pinched_hand_at(0.5))
    events = r.update(_open_hand_at(0.4), _pinched_hand_at(0.7))  # left not pinched
    assert events == []
