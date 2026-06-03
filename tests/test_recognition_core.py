from __future__ import annotations

from pathlib import Path

import yaml

from handos.dsl.parser import parse_config
from handos.dsl.dispatcher import ActionDispatcher
from handos.recognizer.sequence import SequenceMatcher
from handos.hid.macos import MacOSHID

CONFIG = Path("config/default_gestures.yaml")


def test_default_config_parses():
    doc = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg = parse_config(doc)
    assert cfg.default_mode in cfg.modes
    assert cfg.rules


def test_pinch_tap_drives_click_end_to_end():
    doc = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg = parse_config(doc)
    hid = MacOSHID(dry_run=True)
    dispatcher = ActionDispatcher(hid, mode=cfg.default_mode)
    default_rules = [r for r in cfg.rules if r.mode == cfg.default_mode]
    matcher = SequenceMatcher(default_rules)
    frames = [(set(), 0), ({"PINCH"}, 10), ({"PINCH"}, 150), (set(), 160)]
    for prims, t in frames:
        for rule in matcher.update(set(prims), t):
            dispatcher.dispatch(rule)
    assert ("click", "left", True) in hid.events
    assert ("click", "left", False) in hid.events
