# HandOS

**Control your Mac with hand gestures — through your webcam, in real time.**

HandOS watches your webcam, recognizes hand gestures, and injects them into macOS
as native input — so the cursor moves, clicks land, and scrolls happen exactly as
if they came from a trackpad. Point to move, pinch to click, two fingers to
scroll, and use **both hands at once**.

<!-- DEMO: record a ~20–30s clip (point-to-move, pinch-click, two-handed move+click, zoom) and drop it in. -->
![HandOS demo](docs/demo.gif)
<sub>_Demo GIF — replace `docs/demo.gif` with your recording._</sub>

---

## Highlights

- **Smooth, native cursor control** — landmarks are smoothed with a
  [One-Euro filter](https://gery.casiez.net/1euro/) (adaptive: steady when you
  hold still, snappy when you move) and injected via Quartz `CGEvent`, not screen
  automation. Held-still jitter drops from **~27 px to ~6 px**.
- **Two-handed, simultaneous** — each hand is tracked and acts independently:
  move the cursor with one hand while you click, scroll, or fire shortcuts with
  the other. Plus combined two-hand gestures (pinch both hands and spread to
  **zoom**).
- **A real gesture DSL** — mappings live in a YAML config parsed by a
  [Lark](https://github.com/lark-parser/lark) grammar into an AST. Remap any
  gesture, gate gestures per-app (`when:`), define modes, target a hand
  (`hand: left/right/any/both`) — no code.
- **From-scratch signal processing** — constant-velocity & constant-acceleration
  Kalman filters in pure NumPy, a greedy-with-timeout sequence matcher, and a
  geometry-based primitive recognizer.
- **Observability built in** — `handos check` verifies permissions + fps,
  `handos benchmark` reports latency/jitter from a SQLite trace log, a live Rich
  HUD shows status, and you can `record`/`replay` sessions.
- **156 tests**, layered architecture, fully type-hinted.

---

## Quickstart

Requires **macOS** (Apple Silicon or Intel) and **Python 3.11+**.

```bash
# 1. Install (editable, with dev deps)
python -m pip install -e ".[dev]"

# 2. Check your setup (camera / accessibility / screen-recording / fps)
handos check

# 3. Run it — with the debug overlay and live stats HUD
handos start --debug --hud
```

On first run, HandOS downloads the MediaPipe hand model (~7 MB) to
`~/.handos/models/` and writes a default config to `~/.handos/handos.yaml`.

Press **`q`** or **`Esc`** in the overlay window (or `Ctrl-C`) to stop.

> **Important — grant permissions first.** macOS will prompt for **Camera**.
> You must also grant **Accessibility** (System Settings → Privacy & Security →
> Accessibility → add your terminal app), or HandOS runs but the cursor won't
> move — input injection is silently blocked without it. `handos check` tells you
> exactly what's missing.

---

## Default gestures

| Gesture | Action |
|---|---|
| ☝️ **Point** *or* 🖐️ **open hand** | Move the cursor |
| 🤏 **Pinch** (thumb + index), quick | Left click |
| 🤏 **Pinch + hold**, then move | Click-and-drag |
| ✊ **Fist** | Right click |
| ✌️ **Two fingers** (index + middle) | Scroll (move them up/down) |
| 🤏🤏 **Both hands pinched → spread/close** | Zoom in / out *(opt-in)* |

Double-click = pinch twice quickly (macOS turns two fast clicks into a
double-click natively). Both hands work at once — e.g. point with your right hand
to move the cursor while pinching with your left to click.

---

## Customize your gestures

Everything is config-driven. Open your config in your editor:

```bash
handos config
```

A rule maps a **match expression** to an **action**:

```yaml
modes:
  default:
    - name: left_click
      match: "PINCH hold 0..350ms"      # pinch released within 350 ms
      action: {type: click, button: left}

    - name: next_space
      match: "FIST > SWIPE_RIGHT gap 400ms"   # a sequence, within 400 ms
      action: {type: key_combo, keys: [ctrl, right]}

    - name: zoom_mute                    # per-app: only when Zoom is frontmost
      match: "OPEN_PALM hold 400ms"
      when: {active_app: "us.zoom.xos"}
      action: {type: key_combo, keys: [cmd, shift, a]}

    - name: left_only_scroll             # only the left hand
      match: "TWO_FINGER"
      hand: left
      action: {type: scroll_control}
```

**Match syntax:** `PRIMITIVE [hold MIN..MAXms | hold MINms] [> PRIMITIVE ...] [gap Nms]`

- Primitives: `POINT TWO_FINGER OPEN_PALM FIST L_SHAPE THUMBS_UP PINCH SWIPE_{LEFT,RIGHT,UP,DOWN}`
- Combined (for `hand: both`): `ZOOM_IN ZOOM_OUT`
- `hold` = timing window on the gesture; `>` = a sequence; `gap` = max time between steps.
- `hand:` = `left` · `right` · `any` (default) · `both`.
- `when: {active_app: "<bundle.id>"}` = only fire in that app.

**Action types:** `cursor_control`, `scroll_control`, `click`, `drag_start`,
`key_combo`, `shell`, `switch_mode`.

**Tune the cursor feel** under `settings.cursor`:

```yaml
settings:
  cursor:
    smoothing: oneeuro   # or "kalman"
    min_cutoff: 1.0      # lower = smoother (more lag) when moving slowly
    beta: 0.5            # higher = snappier when moving fast
    deadzone_px: 4
  cursor_hand: right     # which hand drives the cursor when both want it
```

---

## How it works

```
webcam ─► MediaPipe HandLandmarker (Task API, 2 hands)
        ─► per hand:  geometry primitives ─► temporal debounce
                      ─► greedy sequence matcher ─► action dispatcher
                      ─► One-Euro smoothing ─► affine calibration ─► CGEvent
        ─► cursor arbitration (one OS cursor, dominant hand)
        ─► snapshot ─► OpenCV overlay (thread 2) + Rich HUD
```

A few pieces worth calling out:

- **`kalman.py`** — constant-velocity (`[x,y,vx,vy]`) and constant-acceleration
  (`[x,y,vx,vy,ax,ay]`) Kalman filters from scratch in NumPy, with a velocity-based
  selector. (The cursor defaults to the One-Euro filter; the Kalman path is
  selectable and used for the velocity model.)
- **`recognizer/`** — geometry primitives (finger extension from wrist distances),
  a temporal stabilizer that kills single-frame flicker, and a
  greedy-with-timeout sequence matcher (so a single primitive doesn't fire when a
  longer sequence might still arrive).
- **`dsl/`** — a Lark grammar for the gesture mini-language, a parser that builds
  an AST of rules, and a dispatcher with per-app (`when:`) and mode gating.
- **`hid/macos.py`** — native input via `CGEventCreateMouseEvent` /
  `CGEventCreateScrollWheelEvent` / `CGEventCreateKeyboardEvent`, plus
  dt-normalized scroll momentum. No PyAutoGUI, no AppleScript.
- **`engine.py`** — the multi-hand inference engine: per-hand state, continuous
  controls (cursor/scroll derived from the held pose) vs discrete actions
  (click/keys via the matcher), and single-cursor arbitration to a dominant hand.
- **Threading** — inference runs on one thread and never blocks on display; the
  OpenCV overlay runs on the main thread (a macOS requirement) and pulls
  snapshots from a `maxsize=1` queue.

---

## CLI

| Command | What it does |
|---|---|
| `handos start [--debug] [--hud] [--dry-run]` | Run the controller. `--debug` shows the camera overlay; `--hud` shows the Rich stats panel; `--dry-run` injects no real input. |
| `handos check` | Verify Camera / Accessibility / Screen-Recording permissions and benchmark fps. |
| `handos config` | Open your gesture config in `$EDITOR`. |
| `handos calibrate` | Four-corner affine calibration for cursor accuracy. |
| `handos record --output s.hdf5 --label POINT` | Record landmarks + timestamps to a file. |
| `handos replay --input s.hdf5` | Replay a recording through the engine (no webcam). |
| `handos benchmark` | Print latency percentiles + Kalman jitter from `~/.handos/traces.db`. |

---

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest -q            # 156 tests
```

```
handos/
  pipeline.py        # MediaPipe Task API, two hands
  kalman.py          # CV/CA Kalman filters (from scratch)
  filters.py         # One-Euro filter
  cursor.py          # landmark → smoothing → affine → CGEvent
  calibration.py     # estimateAffinePartial2D
  hid/               # AbstractHID + Quartz CGEvent backend
  recognizer/        # primitives, sequence matcher, two-hand recognizer
  dsl/               # Lark grammar, parser, dispatcher
  engine.py          # multi-hand inference engine
  overlay.py         # OpenCV debug overlay
  hud_stats.py       # Rich terminal HUD
  telemetry.py       # SQLite trace log
  recording.py       # HDF5 record/replay
  main.py            # CLI + thread orchestration
config/default_gestures.yaml
docs/superpowers/    # design specs + implementation plans
```

Design specs and the (test-driven) implementation plans for every subsystem live
in `docs/superpowers/`.

---

## Limitations & roadmap

- **macOS only** (input injection is Quartz `CGEvent`).
- Webcam gesture control is best for **deliberate, occasional actions** — holding
  your hand up for hours isn't comfortable (true of all webcam gesture systems).
- Handedness is inferred from a mirrored frame; if it reads swapped on your
  camera, flip `settings.cursor_hand`.
- **Deferred:** an ONNX MLP gesture classifier (`record` → `train` → ONNX) to
  replace hand-tuned geometry thresholds; a Linux input backend.

---

## License

MIT (add a `LICENSE` file before publishing).

---

*Built as an exploration of real-time computer vision, signal processing, and
native OS input — from MediaPipe landmarks to a smooth cursor.*
