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
