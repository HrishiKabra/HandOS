from __future__ import annotations

from handos.dsl.nodes import Action, GestureRule, TimingConstraints, WhenClause
from handos.dsl.dispatcher import ActionDispatcher
from handos.hid.macos import MacOSHID


def _rule(name, action, when=None, mode="default"):
    return GestureRule(
        name=name, mode=mode, sequence=("PINCH",),
        timing=TimingConstraints(), action=action, when=when,
    )


def test_click_action_emits_button_pair():
    hid = MacOSHID(dry_run=True)
    d = ActionDispatcher(hid)
    d.dispatch(_rule("c", Action("click", {"button": "left"})))
    assert ("click", "left", True) in hid.events
    assert ("click", "left", False) in hid.events


def test_key_combo_action():
    hid = MacOSHID(dry_run=True)
    d = ActionDispatcher(hid)
    d.dispatch(_rule("k", Action("key_combo", {"keys": ["cmd", "shift", "a"]})))
    assert ("key_combo", ("cmd", "shift", "a")) in hid.events


def test_switch_mode_updates_mode_manager():
    hid = MacOSHID(dry_run=True)
    d = ActionDispatcher(hid)
    d.dispatch(_rule("m", Action("switch_mode", {"target": "scroll"})))
    assert d.current_mode == "scroll"


def test_control_actions_set_control_state():
    hid = MacOSHID(dry_run=True)
    d = ActionDispatcher(hid)
    d.dispatch(_rule("p", Action("cursor_control")))
    assert d.control == "cursor"
    d.dispatch(_rule("s", Action("scroll_control")))
    assert d.control == "scroll"


def test_when_clause_blocks_when_app_mismatches():
    hid = MacOSHID(dry_run=True)
    d = ActionDispatcher(hid, active_app=lambda: "com.apple.Safari")
    rule = _rule("z", Action("key_combo", {"keys": ["cmd", "a"]}),
                 when=WhenClause(active_app="us.zoom.xos"))
    assert d.dispatch(rule) is False
    assert not hid.events


def test_when_clause_allows_when_app_matches():
    hid = MacOSHID(dry_run=True)
    d = ActionDispatcher(hid, active_app=lambda: "us.zoom.xos")
    rule = _rule("z", Action("key_combo", {"keys": ["cmd", "a"]}),
                 when=WhenClause(active_app="us.zoom.xos"))
    assert d.dispatch(rule) is True
    assert ("key_combo", ("cmd", "a")) in hid.events


def test_shell_action_uses_injected_runner():
    hid = MacOSHID(dry_run=True)
    calls = []
    d = ActionDispatcher(hid, shell_runner=calls.append)
    d.dispatch(_rule("sh", Action("shell", {"command": "open -a Calculator"})))
    assert calls == ["open -a Calculator"]


def test_dispatch_blocked_for_wrong_mode():
    hid = MacOSHID(dry_run=True)
    d = ActionDispatcher(hid, mode="default")
    scroll_rule = _rule("s", Action("scroll_control"), mode="scroll_mode")
    assert d.dispatch(scroll_rule) is False
    assert d.control is None


def test_drag_start_then_other_action_releases_button():
    hid = MacOSHID(dry_run=True)
    d = ActionDispatcher(hid)
    d.dispatch(_rule("d", Action("drag_start", {"button": "left"})))
    assert ("click", "left", True) in hid.events
    # A subsequent non-drag action must release the held button.
    d.dispatch(_rule("c", Action("cursor_control")))
    assert ("click", "left", False) in hid.events
    assert d.control == "cursor"


def test_release_drag_is_idempotent_and_releases():
    hid = MacOSHID(dry_run=True)
    d = ActionDispatcher(hid)
    d.dispatch(_rule("d", Action("drag_start", {"button": "left"})))
    d.release_drag()
    releases = [e for e in hid.events if e == ("click", "left", False)]
    assert len(releases) == 1
    d.release_drag()  # idempotent, no extra release
    releases = [e for e in hid.events if e == ("click", "left", False)]
    assert len(releases) == 1
