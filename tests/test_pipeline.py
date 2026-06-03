from __future__ import annotations

from types import SimpleNamespace

from handos.pipeline import extract_landmarks


def test_extract_landmarks_from_result():
    hand = [SimpleNamespace(x=0.1 * i, y=0.2 * i, z=0.0) for i in range(21)]
    result = SimpleNamespace(hand_landmarks=[hand])
    out = extract_landmarks(result)
    assert out is not None
    assert len(out) == 21
    assert out[8].x == 0.1 * 8


def test_extract_landmarks_returns_none_when_empty():
    assert extract_landmarks(SimpleNamespace(hand_landmarks=[])) is None
    assert extract_landmarks(SimpleNamespace(hand_landmarks=None)) is None
