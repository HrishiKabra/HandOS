from __future__ import annotations

from types import SimpleNamespace

from handos.pipeline import HandFrame, extract_hands


def _hand(n_offset=0.0):
    return [SimpleNamespace(x=0.1 + n_offset, y=0.2, z=0.0) for _ in range(21)]


def _result(pairs):
    # pairs: list of (handedness_label, landmarks)
    handedness = [[SimpleNamespace(category_name=h)] for h, _ in pairs]
    return SimpleNamespace(
        hand_landmarks=[lm for _, lm in pairs],
        handedness=handedness,
    )


def test_extract_hands_two_hands_normalized():
    # MediaPipe labels on the mirrored frame are swapped to user-frame.
    res = _result([("Left", _hand(0.0)), ("Right", _hand(0.5))])
    hands = extract_hands(res)
    assert len(hands) == 2
    labels = {h.handedness for h in hands}
    assert labels == {"left", "right"}
    assert all(isinstance(h, HandFrame) for h in hands)
    assert all(len(h.landmarks) == 21 for h in hands)


def test_extract_hands_empty():
    assert extract_hands(SimpleNamespace(hand_landmarks=[], handedness=[])) == []
    assert extract_hands(SimpleNamespace(hand_landmarks=None, handedness=None)) == []
