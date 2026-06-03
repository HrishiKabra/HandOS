from __future__ import annotations

from handos.dsl.nodes import Action, GestureRule, TimingConstraints, WhenClause
from handos.dsl.dispatcher import ActionDispatcher
from handos.hid.macos import MacOSHID


def _rule(name, action, when=None, mode="default"):
    return GestureRule(
        name=name, mode=mode, sequence=("PINCH",),
        timing=TimingConstraints(), action=action, when=when,
    )


def test_click_emits_button_pair_and_returns_none():
    hid = MacOSHID(dry_run=True)
    d = ActionDispatcher(hid)
    assert d.dispatch(_rule("c", Action("click", {"button": "left"}))) is None
    assert ("click", "left", True) in hid.events
    assert ("click", "left", False) in hid.events


def test_control_actions_return_directives():
    hid = MacOSHID(dry_run=True)
    d = ActionDispatcher(hid)
    assert d.dispatch(_rule("p", Action("cursor_control"))) == "cursor"
    assert d.dispatch(_rule("s", Action("scroll_control"))) == "scroll"
    assert d.dispatch(_rule("d", Action("drag_start", {"button": "left"}))) == "drag"


def test_key_combo_applied():
    hid = MacOSHID(dry_run=True)
    d = ActionDispatcher(hid)
    assert d.dispatch(_rule("k", Action("key_combo", {"keys": ["cmd", "shift", "a"]}))) is None
    assert ("key_combo", ("cmd", "shift", "a")) in hid.events


def test_switch_mode_updates_mode():
    hid = MacOSHID(dry_run=True)
    d = ActionDispatcher(hid)
    d.dispatch(_rule("m", Action("switch_mode", {"target": "scroll"})))
    assert d.current_mode == "scroll"


def test_when_gates_by_app():
    hid = MacOSHID(dry_run=True)
    d = ActionDispatcher(hid, active_app=lambda: "com.apple.Safari")
    rule = _rule("z", Action("key_combo", {"keys": ["cmd", "a"]}),
                 when=WhenClause(active_app="us.zoom.xos"))
    assert d.dispatch(rule) is None
    assert not hid.events


def test_shell_uses_injected_runner():
    hid = MacOSHID(dry_run=True)
    calls = []
    d = ActionDispatcher(hid, shell_runner=calls.append)
    d.dispatch(_rule("sh", Action("shell", {"command": "open -a Calculator"})))
    assert calls == ["open -a Calculator"]
