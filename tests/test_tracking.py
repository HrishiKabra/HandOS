from __future__ import annotations

from handos.tracking import TrackingState


def test_starts_lost():
    t = TrackingState(coast_frames=10)
    assert t.state == "LOST"
    assert not t.tracking


def test_found_sets_tracking():
    t = TrackingState(coast_frames=10)
    t.update(present=True)
    assert t.state == "TRACKING"
    assert t.tracking


def test_coasts_then_declares_lost():
    t = TrackingState(coast_frames=3)
    t.update(present=True)
    for _ in range(3):
        t.update(present=False)
        assert t.state == "COASTING"
        assert t.tracking  # still allowed to coast (predict-only)
    t.update(present=False)  # 4th miss exceeds coast budget
    assert t.state == "LOST"
    assert not t.tracking


def test_reacquire_resets_coast():
    t = TrackingState(coast_frames=2)
    t.update(present=True)
    t.update(present=False)
    t.update(present=True)
    assert t.state == "TRACKING"
    t.update(present=False)
    assert t.state == "COASTING"  # budget was reset by the reacquire
