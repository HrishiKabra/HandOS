# HandOS Config UX & Cleaner Defaults Implementation Plan (Phase 3, Plan B)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the (already config-driven) gesture mappings discoverable — `handos config` opens the user config in `$EDITOR`, creating it from the bundled default on first run — and ship a cleaner, mode-free default gesture set (trackpad-style two-finger scroll instead of a flicker-prone mode switch) plus the cursor smoothing block.

**Architecture:** A small `ensure_user_config()` helper copies the bundled `config/default_gestures.yaml` to `~/.handos/handos.yaml` if absent. `handos config` ensures it then launches `$EDITOR` (via `click.edit`/`launch`). `start` calls `ensure_user_config()` so first run writes a real editable file. The default config is rewritten to a simpler set using only HID-supported actions.

**Tech Stack:** Click (`click.edit`, `click.launch`), the Phase 1/2 config plumbing.

**Reference spec:** `docs/superpowers/specs/2026-06-03-handos-phase3-multihand-design.md` (Plan B).

**Note on the default set:** the new defaults avoid the POINT↔L_SHAPE mode-switch flicker by using `TWO_FINGER` for scroll directly (no scroll mode), and use only actions the current HID supports (cursor/click/drag/scroll/key_combo/shell — no media/consumer keys yet).

---

## File structure (this plan)

- Modify: `handos/constants.py` — (uses existing `default_config_path`, `CONFIG_FILENAME`)
- Create: `handos/config_io.py` — `ensure_user_config`, `bundled_default_config_path`
- Modify: `handos/main.py` — `config` command; `start` ensures the user config; `_resolve_config_path` uses the helper
- Rewrite: `config/default_gestures.yaml` — cleaner defaults + cursor block
- Tests: `tests/test_config_io.py`, `tests/test_recognition_core.py` (verify the new default still drives a click)

Gate: this plan's test files plus the full suite green.

---

## Task 1: Config install helper

**Files:** Create `handos/config_io.py`, `tests/test_config_io.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_config_io.py`:

```python
from __future__ import annotations

from pathlib import Path

from handos.config_io import bundled_default_config_path, ensure_user_config


def test_bundled_default_exists():
    assert bundled_default_config_path().exists()


def test_ensure_user_config_creates_from_bundled(tmp_path):
    dest = tmp_path / "handos.yaml"
    created = ensure_user_config(dest)
    assert created is True
    assert dest.exists()
    assert dest.read_text(encoding="utf-8").strip() != ""


def test_ensure_user_config_is_idempotent(tmp_path):
    dest = tmp_path / "handos.yaml"
    ensure_user_config(dest)
    dest.write_text("# user edits\nmodes: {default: []}\n", encoding="utf-8")
    created = ensure_user_config(dest)
    assert created is False
    assert "# user edits" in dest.read_text(encoding="utf-8")  # not overwritten
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_config_io.py -q` → FAIL.

- [ ] **Step 3: Implement**

Create `handos/config_io.py`:

```python
from __future__ import annotations

import shutil
from pathlib import Path

from .constants import default_config_path


def bundled_default_config_path() -> Path:
    """The default_gestures.yaml shipped in the repo/package."""
    return Path(__file__).parent.parent / "config" / "default_gestures.yaml"


def ensure_user_config(dest: Path | None = None) -> bool:
    """Copy the bundled default to the user config if it does not exist.

    Returns True if the file was created, False if it already existed."""
    target = Path(dest) if dest is not None else default_config_path()
    if target.exists():
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(bundled_default_config_path(), target)
    return True


__all__ = ["bundled_default_config_path", "ensure_user_config"]
```

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_config_io.py -q` → PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add handos/config_io.py tests/test_config_io.py
git commit -m "feat: add user config install helper"
```

---

## Task 2: `handos config` command + first-run install

**Files:** Modify `handos/main.py`; Test `tests/test_config_io.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_config_io.py`:

```python
from click.testing import CliRunner


def test_config_command_creates_and_reports(tmp_path, monkeypatch):
    from handos import config_io
    from handos.main import main

    dest = tmp_path / "handos.yaml"
    monkeypatch.setattr(config_io, "default_config_path", lambda: dest)
    # Avoid launching a real editor in tests.
    import handos.main as main_mod
    monkeypatch.setattr(main_mod.click, "launch", lambda *a, **k: 0)

    result = CliRunner().invoke(main, ["config"])
    assert result.exit_code == 0
    assert dest.exists()
    assert str(dest) in result.output
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -m pytest tests/test_config_io.py -k config_command -q` → FAIL.

- [ ] **Step 3: Implement**

In `handos/main.py`, add the command (after `check`):

```python
@main.command()
def config():
    """Open the gesture config in your editor (creating it on first run)."""
    from .config_io import ensure_user_config
    from .constants import default_config_path

    path = default_config_path()
    created = ensure_user_config(path)
    if created:
        click.echo(f"Created default config: {path}")
    click.echo(f"Opening {path}")
    click.launch(str(path))
```

Also make `start` write a real user config on first run: in the `start`
command, right after loading the config path, ensure the user file exists. Add
near the top of `start`, before `config = _load_config(...)`:

```python
    from .config_io import ensure_user_config

    if config_path is None:
        ensure_user_config()
```

(So `handos start` with no `--config` creates `~/.handos/handos.yaml` from the
bundled default the first time, then loads it.)

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -m pytest tests/test_config_io.py -q` → PASS.

- [ ] **Step 5: Commit**

```bash
git add handos/main.py tests/test_config_io.py
git commit -m "feat: add config command and first-run config install"
```

---

## Task 3: Cleaner default gesture config

**Files:** Rewrite `config/default_gestures.yaml`; Test `tests/test_recognition_core.py`

- [ ] **Step 1: Update the integration test for the new default**

The existing `tests/test_recognition_core.py::test_pinch_tap_drives_click_end_to_end`
feeds a ~150ms PINCH tap and expects a left click. The new default keeps a
`PINCH hold 0..350ms -> click` rule, so the test still holds — but confirm by
reading it. If its frames produce a tap within 350ms (they do: pinch at t=10,150
then release at 160), no change is needed. Leave the test as-is unless it fails.

- [ ] **Step 2: Rewrite the default config**

Replace `config/default_gestures.yaml` with:

```yaml
# HandOS default gestures. Edit this file (handos config) to remap.
# Match syntax: PRIMITIVE [hold MIN..MAXms | hold MINms] [> PRIMITIVE ...] [gap Nms]
# Primitives: POINT TWO_FINGER OPEN_PALM FIST L_SHAPE THUMBS_UP PINCH
#             SWIPE_LEFT SWIPE_RIGHT SWIPE_UP SWIPE_DOWN

settings:
  default_mode: default
  pinch_threshold: 0.05
  cursor:
    smoothing: oneeuro   # "oneeuro" (smooth, adaptive) or "kalman"
    min_cutoff: 1.0      # lower = smoother (more lag) when moving slowly
    beta: 0.5            # higher = snappier when moving fast
    deadzone_px: 4

modes:
  default:
    # Move the cursor with your index finger.
    - name: move
      match: "POINT"
      action: {type: cursor_control}

    # Pinch and release quickly to click; pinch and hold to drag.
    - name: left_click
      match: "PINCH hold 0..350ms"
      action: {type: click, button: left}
    - name: drag
      match: "PINCH hold 350ms"
      action: {type: drag_start}

    # Two fingers out = trackpad-style scroll (move them up/down).
    - name: scroll
      match: "TWO_FINGER"
      action: {type: scroll_control}

    # Fist, then swipe to switch desktops/spaces.
    - name: next_space
      match: "FIST > SWIPE_RIGHT gap 400ms"
      action: {type: key_combo, keys: [ctrl, right]}
    - name: prev_space
      match: "FIST > SWIPE_LEFT gap 400ms"
      action: {type: key_combo, keys: [ctrl, left]}

    # Open palm, held, opens Mission Control.
    - name: mission_control
      match: "OPEN_PALM hold 600ms"
      action: {type: shell, command: "open -a 'Mission Control'"}

# --- Advanced examples (uncomment / adapt) ---
# Per-app gesture (only when Zoom is frontmost):
#   - name: zoom_mute
#     match: "OPEN_PALM hold 400ms"
#     when: {active_app: "us.zoom.xos"}
#     action: {type: key_combo, keys: [cmd, shift, a]}
#
# Modes let you switch gesture sets (add a second key under `modes:`):
#   - name: enter_scroll
#     match: "L_SHAPE hold 500ms"
#     action: {type: switch_mode, target: scroll_mode}
```

- [ ] **Step 3: Verify the default parses and drives a click**

Run: `python3 -m pytest tests/test_recognition_core.py -q` → PASS (2 tests).
Also: `python3 -c "import yaml; from handos.dsl.parser import parse_config; c=parse_config(yaml.safe_load(open('config/default_gestures.yaml'))); print(c.default_mode, len(c.rules), 'rules')"`.

- [ ] **Step 4: Run the full suite + commit**

Run: `python3 -m pytest -q` → all green.

```bash
git add config/default_gestures.yaml tests/test_recognition_core.py
git commit -m "feat: cleaner mode-free default gesture set"
```

---

## Done criteria (Plan B)

- [ ] `ensure_user_config` installs the bundled default to `~/.handos/handos.yaml` once; idempotent.
- [ ] `handos config` creates (first run) and opens the config in `$EDITOR`; `handos start` writes the user config on first run.
- [ ] The default config is simpler (two-finger scroll, no mode-switch flicker), uses only supported actions, and includes the cursor smoothing block + commented advanced examples.
- [ ] Full suite green.

## On-device validation
- `handos config` → opens `~/.handos/handos.yaml`; edit a mapping, save, re-run `handos start`.
- New defaults: index = move, pinch tap = click, pinch hold = drag, two fingers = scroll, fist+swipe = switch desktop, open-palm hold = Mission Control.
