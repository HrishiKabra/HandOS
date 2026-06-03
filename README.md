# HandOS

HandOS turns a built-in webcam into a native macOS input device. It detects hand
gestures in real time and converts them into cursor movement, clicks, drags,
scrolls, key combos, and shell commands — all through `CGEvent` injection, with
no `PyAutoGUI`, `xdotool`, or AppleScript cursor hacks.

---

## Architecture

HandOS is organized as a series of thin, independently testable layers:

```
Camera (OpenCV)
  └─ HandLandmarkerPipeline   handos/pipeline.py
       MediaPipe Task API (VIDEO mode), auto-downloads hand_landmarker.task
       yields (frame, 21 landmarks, timestamp)
         │
         ▼
  InferenceEngine              handos/engine.py
       TrackingState (coast/HAND_LOST) ── handos/tracking.py
       PrimitiveRecognizer             ── handos/recognizer/primitives.py
       SequenceMatcher (Lark DSL)      ── handos/recognizer/sequence.py
       ActionDispatcher (when:/modes)  ── handos/dsl/dispatcher.py
       CursorTracker (Kalman + affine) ── handos/cursor.py
       ScrollMomentum                  ── handos/hid/macos.py
       MacOSHID (CGEvent injection)    ── handos/hid/macos.py
         │
         ▼ Snapshot
  Thread 2: OpenCV overlay            handos/overlay.py
       draw_overlay → OverlayWindow (imshow)
         │
         ▼ (deferred, not yet wired)
  Thread 3: Rich HUD                  handos/hud.py
```

Two threads run in `handos start`:

- **Thread 1 (inference, ~30 fps):** camera capture → MediaPipe → `InferenceEngine.process()` → `Snapshot` pushed to a `queue.Queue(maxsize=1)`.
- **Thread 2 (overlay, ~15 fps, only with `--debug`):** non-blocking pop from the queue → `draw_overlay` → `OverlayWindow.show`.

The mediapipe camera/CGEvent edges are validated on-device. Everything else —
landmark extraction, tracking state, primitive detection, sequence matching,
cursor deltas, overlay rendering, and the threaded orchestration — is covered by
unit tests using injected fakes.

**Deferred (not yet wired):** ONNX MLP gesture classifier + `train`, HDF5
record/replay, Rich HUD (Thread 3), SQLite telemetry + `benchmark`, full
`handos check`.

---

## Install

```bash
python -m pip install -e ".[dev]"
```

On the first `handos start`, the MediaPipe hand landmarker model (~9 MB) is
auto-downloaded to `~/.handos/models/hand_landmarker.task`. Subsequent starts
skip the download.

---

## macOS Permissions

Two permissions are required:

1. **Camera** — HandOS opens the default camera via OpenCV. macOS will prompt
   on first launch. Grant via System Settings → Privacy & Security → Camera.

2. **Accessibility** — Required for `CGEvent` injection (cursor movement and
   clicks). Without it, `handos start` runs but cursor events are silently
   dropped.
   Grant via System Settings → Privacy & Security → Accessibility → add your
   Terminal emulator (or the Python binary if running directly).

---

## Usage

```bash
# Start gesture control (inference only, no debug window)
handos start

# Start with the OpenCV debug overlay (landmarks, skeleton, FPS, gesture label)
handos start --debug

# Run the inference loop without injecting real OS events (for testing)
handos start --dry-run

# Use a specific config file
handos start --config /path/to/handos.yaml

# Open a different camera
handos start --camera-index 1

# Four-corner affine calibration — improves cursor accuracy at screen edges
handos calibrate
```

Calibration saves a 3×3 affine matrix to `~/.handos/calibration.json`. Without
it, normalized camera coordinates are scaled linearly to the screen size.

---

## Gesture Reference

| Primitive | Description | Default Action |
|---|---|---|
| `POINT` | Index extended, others curled | Cursor control (mode: default) |
| `PINCH` hold 0..300 ms | Thumb tip meets index tip briefly | Left click |
| `PINCH` hold 300 ms+ | Thumb tip meets index tip, sustained | Drag start |
| `FIST > SWIPE_RIGHT` | Closed fist then rightward swipe | Ctrl+Right (switch app) |
| `OPEN_PALM` hold 400 ms | All fingers extended, sustained | Zoom mute (when: Zoom frontmost) |
| `OPEN_PALM` hold 600 ms | All fingers extended, sustained (elsewhere) | Open Mission Control |
| `L_SHAPE` hold 500 ms | Index + thumb extended (others curled) | Switch to scroll mode |
| `POINT` (scroll mode) | Index extended in scroll mode | Scroll control |
| `L_SHAPE` hold 500 ms (scroll mode) | L-shape in scroll mode | Switch back to default |
| `SWIPE_LEFT / SWIPE_RIGHT / SWIPE_UP / SWIPE_DOWN` | Rapid fingertip movement | Configurable |

The 10 recognized primitives are: `POINT`, `TWO_FINGER`, `OPEN_PALM`, `FIST`,
`L_SHAPE`, `THUMBS_UP`, `PINCH`, `SWIPE_LEFT`, `SWIPE_RIGHT`, `SWIPE_UP`,
`SWIPE_DOWN` (11 total: 7 pose + 4 swipe).

---

## Adding Custom Gestures

Edit `~/.handos/handos.yaml` (or `config/default_gestures.yaml` in the repo):

```yaml
settings:
  default_mode: default
  pinch_threshold: 0.05

modes:
  default:
    - name: my_gesture
      match: "POINT hold 500ms"
      action: {type: shell, command: "open -a Safari"}

    - name: app_switch
      match: "FIST > SWIPE_RIGHT gap 400ms"
      action: {type: key_combo, keys: [cmd, tab]}

    - name: zoom_mute
      match: "OPEN_PALM hold 400ms"
      when: {active_app: "us.zoom.xos"}
      action: {type: key_combo, keys: [cmd, shift, a]}

    - name: enter_scroll
      match: "L_SHAPE hold 500ms"
      action: {type: switch_mode, target: scroll_mode}

  scroll_mode:
    - name: scroll
      match: "POINT"
      action: {type: scroll_control}
    - name: exit_scroll
      match: "L_SHAPE hold 500ms"
      action: {type: switch_mode, target: default}
```

### Match-expression mini-language

```
PRIMITIVE [hold MIN..MAXms | hold MINms] [> PRIMITIVE ...] [gap Nms]
```

- `POINT` — simple instantaneous primitive; matches as long as the pose is held.
- `POINT hold 300ms` — hold for **at least** 300 ms.
- `PINCH hold 0..300ms` — hold for between 0 and 300 ms (tap window).
- `FIST > SWIPE_RIGHT gap 400ms` — a sequence: FIST followed by SWIPE_RIGHT
  within a 400 ms gap.
- `>` chains steps; each step may have its own `hold` clause.
- `gap Nms` applies to the entire sequence (time allowed between steps).

### `when:` gating

```yaml
when: {active_app: "us.zoom.xos"}
```

The rule fires only when the frontmost macOS application matches the given bundle
identifier. Omit `when:` to match in any app.

### Modes

Rules belong to a named mode (the `modes:` key). Only rules in the current mode
are active. Use `switch_mode` to transition:

```yaml
action: {type: switch_mode, target: scroll_mode}
```

### Action types

| Type | Parameters | Effect |
|---|---|---|
| `cursor_control` | — | Index fingertip drives the cursor |
| `scroll_control` | — | Index fingertip vertical movement scrolls |
| `click` | `button: left\|right\|middle` | Single mouse click |
| `drag_start` | `button: left\|right\|middle` | Press and hold mouse button |
| `key_combo` | `keys: [list of key names]` | Press a key combination |
| `shell` | `command: "..."` | Launch a shell command |
| `switch_mode` | `target: mode_name` | Switch the active gesture mode |

---

## On-Device Validation Checklist

Run these after granting Camera and Accessibility permissions:

- [ ] `handos start --debug` → OpenCV window opens showing mirrored camera with
  landmarks, skeleton, gesture label, and FPS counter.
- [ ] Point (index finger extended, others curled) → cursor follows the fingertip
  smoothly with Kalman filtering.
- [ ] Pinch (thumb+index tips touching) held under 300 ms → single left click fires.
- [ ] Pinch held over 300 ms → drag starts; release hand to drop.
- [ ] `L_SHAPE` held 500 ms → mode switches to `scroll_mode`; index movement now
  scrolls; momentum coasts briefly after stopping.
- [ ] `L_SHAPE` held 500 ms in scroll mode → returns to `default`.
- [ ] With Zoom frontmost: `OPEN_PALM` held 400 ms → mutes/unmutes (Cmd+Shift+A).
  Same gesture in another app → no action (the `when:` gate blocks it).
- [ ] Remove hand from camera view → cursor freezes within ~10 frames (HAND_LOST
  state); no spurious clicks or scroll events.

---

## Status

**Phase 1 (complete):**
- Signal core: Kalman filtering (`KalmanCV`, `KalmanCA`, `AdaptiveKalman`), calibration, cursor tracking.
- Recognition core: all 11 primitive detectors, sequence/hold matcher, Lark DSL parser, `ActionDispatcher` with `when:` and mode gating.
- Integration: MediaPipe Task API pipeline, `InferenceEngine`, `TrackingState` (coast/HAND_LOST), OpenCV overlay, Click CLI (`start`, `calibrate`), thread orchestration.

**Deferred (Phase 2+):**
- ONNX MLP gesture classifier + `handos train` command.
- HDF5 record/replay (`handos record`, `handos replay`).
- Rich HUD (Thread 3) for live gesture feedback.
- SQLite telemetry + `handos benchmark` command.
- Full `handos check` device-validation command.
- Linux HID backend (uinput / HID gadget).
