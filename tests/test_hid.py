from __future__ import annotations

import pytest

from handos.hid.base import AbstractHID


def test_abstract_hid_cannot_instantiate():
    with pytest.raises(TypeError):
        AbstractHID()  # abstract methods unimplemented


from handos.hid.macos import MacOSHID, ScrollMomentum


def test_macos_hid_dry_run_records_move():
    hid = MacOSHID(dry_run=True)
    hid.move(100.0, 200.0)
    assert hid.events[-1] == ("move", 100.0, 200.0, False)


def test_macos_hid_dry_run_click_pair():
    hid = MacOSHID(dry_run=True)
    hid.click("left", True)
    hid.click("left", False)
    assert hid.events == [("click", "left", True), ("click", "left", False)]


def test_macos_hid_rejects_unknown_button():
    hid = MacOSHID(dry_run=True)
    with pytest.raises(ValueError):
        hid.click("purple", True)


def test_scroll_momentum_decay_is_frame_rate_independent():
    def total_scroll(fps):
        hid = MacOSHID(dry_run=True)
        m = ScrollMomentum(hid, decay=0.85, min_speed=0.01, duration_s=0.4)
        m.start(0.0, 20.0)
        dt = 1.0 / fps
        steps = int(round(0.4 * fps))
        for _ in range(steps):
            m.tick(dt)
        return sum(ev[2] for ev in hid.events if ev[0] == "scroll")

    s30 = total_scroll(30)
    s60 = total_scroll(60)
    # Continuous geometric decay sampled at different rates leaves a small
    # discretization gap (~4% here); tolerance covers it with headroom.
    assert s30 == pytest.approx(s60, rel=0.08)


def test_scroll_momentum_stops_below_min_speed():
    hid = MacOSHID(dry_run=True)
    m = ScrollMomentum(hid, decay=0.5, min_speed=1.0, duration_s=10.0)
    m.start(0.0, 4.0)
    for _ in range(20):
        m.tick(1 / 30)
    assert not m.active


def test_macos_hid_dry_run_records_key_combo():
    hid = MacOSHID(dry_run=True)
    hid.key_combo(["cmd", "shift", "a"])
    assert ("key_combo", ("cmd", "shift", "a")) in hid.events


def test_macos_hid_key_combo_rejects_unknown_key():
    hid = MacOSHID(dry_run=True)
    with pytest.raises(ValueError):
        hid.key_combo(["cmd", "florble"])
