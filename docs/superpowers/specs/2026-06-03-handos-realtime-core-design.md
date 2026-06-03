# HandOS Realtime Core — Design (Phase 1)

Date: 2026-06-03
Status: Approved (design); implementation plan to follow

## Context

HandOS is a real-time hand-gesture laptop controller for macOS. An existing
codebase implements a clean layered pipeline (`pipeline → kalman → cursor →
runtime → cli`) with strong validation and test discipline, but its
implementation choices conflict with the project's non-negotiable tech stack in
most core subsystems. This phase delivers the **core real-time loop**: point,
click, and scroll smoothly with configurable gesture→action mappings, built on
the mandated stack.

### Decisions taken before this design

- **Scope:** Phase 1 only (the core real-time loop), then reassess. The full
  product is ~13 subsystems and cannot be one spec.
- **Existing code:** Hybrid restructure — reuse architecture, Kalman CV math,
  calibration scaffolding, HID clamping discipline, and test patterns;
  restructure into the spec's package layout; rewrite the banned-tech
  subsystems.
- **HID injection:** Use Quartz `CGEvent` per spec (replaces the existing
  `IOHIDUserDevice` virtual-HID module).
- **Lark role:** Lark defines a real grammar for the gesture mini-language
  (trigger / sequence / timing / when expressions) embedded in the YAML config.
  YAML provides document structure; Lark produces the AST.
- **Debug overlay:** Build the inference thread correctly (non-blocking, queue
  out) plus a minimal OpenCV overlay (Thread 2). Defer the Rich HUD (Thread 3)
  and telemetry.
- **Model asset:** Auto-download `hand_landmarker.task` on first run to
  `~/.handos/models/`, cached, URL documented.

## Scope

### In scope (Phase 1)

1. **Pipeline** — MediaPipe Task API `HandLandmarker`; auto-download model;
   single-hand re-identification across frames via proximity association with
   Kalman-state inheritance; graceful degradation (coast predict-only up to 10
   dropped frames, then "hand lost" suppressing gesture events).
2. **Kalman** — `KalmanCV` (state `[x,y,vx,vy]`) and `KalmanCA` (state
   `[x,y,vx,vy,ax,ay]`), both pure NumPy, full predict/update cycle;
   `ModelSelector` switching on velocity magnitude (tunable threshold);
   actual-frame-delta `dt`; deadzone (`deadzone_px`, default 3px) suppressing
   sub-threshold move events.
3. **HID (macOS)** — `CGEventCreateMouseEvent` for cursor + clicks;
   `CGEventCreateScrollWheelEvent` with `kCGScrollEventUnitPixel` for scroll;
   software scroll momentum with dt-normalized decay
   (`velocity *= 0.85 ** (dt / (1/30))`) for ~400ms after a scroll gesture
   ends; Retina logical/physical mapping via `CGDisplayBounds`.
4. **Calibration** — `cv2.estimateAffinePartial2D` with 4 corner points; store
   2×3 affine in `~/.handos/calibration.json`. Fallback to
   normalized→default-screen scaling when uncalibrated.
5. **Primitive recognizer (Stage 1 only)** — geometry from landmark distances
   and angles, using the spec's exact `finger_extended` / `thumb_extended` /
   `pinch_distance` formulas; all 10 gesture classes plus directional swipes;
   `UNKNOWN` for ambiguous inputs.
6. **Sequence matcher** — greedy-with-timeout: do not fire on a single matching
   primitive when a longer sequence rule exists; wait `max_sequence_gap_ms`.
   Per-rule state machine `IDLE → PARTIAL_MATCH(n) → MATCHED`. Enforce
   `min_hold_ms`, `max_hold_ms`, `max_sequence_gap_ms`.
7. **DSL** — Lark grammar for the gesture mini-language → AST nodes
   (`GestureRule` with `sequence`, `TimingConstraints`, `WhenClause`, `Action`);
   YAML surface syntax; `when: active_app` gating via
   `NSWorkspace.sharedWorkspace().frontmostApplication().bundleIdentifier()`
   (pyobjc); `ModeManager`; `ActionDispatcher` (cursor_control, click,
   drag_start, key_combo, shell, switch_mode, scroll_control).
8. **Threading** — Thread 1 (inference, ~30fps, never blocks on display, no
   `time.sleep`) pushes snapshots to a `queue.Queue(maxsize=1)`; Thread 2
   (overlay, ~15fps) pulls non-blocking and draws landmarks + skeleton +
   gesture label + Kalman prediction dot via OpenCV.
9. **CLI** — `handos start [--debug]`, `handos calibrate`.

### Deferred (later phases)

Stage 2 ONNX/MLP classifier + `handos train`; HDF5 `record`/`replay`; Rich HUD
(Thread 3); SQLite telemetry + `handos benchmark`; full `handos check`;
`handos config`.

## Package structure

```
handos/
  __init__.py
  main.py                    # Click CLI + thread orchestration   (replaces cli.py)
  constants.py               # keep/extend
  kalman.py                  # KalmanCV + KalmanCA + ModelSelector (refactor FingertipKalman → CV)
  pipeline.py                # Task API HandLandmarker + re-id + coast (rewrite)
  hid/
    __init__.py
    base.py                  # AbstractHID interface
    macos.py                 # CGEvent implementation + momentum
  recognizer/
    __init__.py
    primitives.py            # spec finger formula, 10 classes (refactor PrimitiveDetector)
    sequence.py              # greedy-with-timeout matcher (extract from runtime.py)
  dsl/
    __init__.py
    grammar.lark
    parser.py                # Lark → AST nodes
    dispatcher.py            # ActionDispatcher, ModeManager, when: clause
  calibration.py             # estimateAffinePartial2D (rewrite transform math)
  cursor.py                  # landmark → affine → absolute CGEvent warp (refactor)
  overlay.py                 # OpenCV debug overlay
config/
  default_gestures.yaml
tests/
  test_kalman.py
  test_primitives.py
  test_sequence.py
  test_dsl.py
  test_calibration.py
  test_hid.py
```

Retired: `hid_device.py` (IOKit). Decomposed: `runtime.py` → `recognizer/` +
`dsl/`. New deps: `lark`, `onnxruntime` (deferred use), pyobjc AppKit for
NSWorkspace/AX. Calibration switches from `getPerspectiveTransform` (banned) to
`estimateAffinePartial2D`.

## Data flow (inference thread, ~30fps)

```
capture frame
  → HandLandmarker.detect(rgb, timestamp_ms)
  → associate detection to tracked hand by proximity (inherit Kalman state)
      ↳ no detection → Kalman coast (predict-only); after 10 frames → HAND_LOST
  → ModelSelector picks CV/CA by velocity; Kalman predict→update with real dt
  → cursor: affine(normalized landmark) → screen point → CGEvent absolute move
  → PrimitiveRecognizer(landmarks) → set of primitives (+ swipes)
  → SequenceMatcher(primitives, t) → matched GestureRule(s)
  → ActionDispatcher: check WhenClause (active_app) + current mode → CGEvent
       click / scroll(+momentum) / key_combo / shell / switch_mode
  → push snapshot {frame, landmarks, prediction, label, mode, fps} to queue
overlay thread: pull non-blocking @15fps → draw
```

## Component decisions

- **Cursor is absolute, not relative.** Affine maps camera-normalized
  coordinates → screen **logical points**; `CGEventCreateMouseEvent` warps to
  that point. Retina mapping uses `CGDisplayBounds` (points). Deadzone in pixels
  suppresses jitter below `deadzone_px`.
- **Kalman model switching migrates state.** Shared `[x,y,vx,vy]` carries over;
  CA zero-initializes `[ax,ay]` on switch; CV drops acceleration on switch.
  Position never resets across a switch.
- **Re-identification** uses nearest-previous-position association within a
  tunable gate; on re-acquisition the inherited Kalman state continues (no
  reset). Single hand in Phase 1.
- **Lark grammar** covers trigger primitives, `:down/:up/:hold`, sequences with
  `within <ms>`, hold ranges (`min_hold_ms..max_hold_ms`), and `when active_app
  == "<bundle>"`. Parser emits frozen AST dataclasses consumed by the matcher
  and dispatcher.
- **Threading** uses `threading.Thread` + `queue.Queue(maxsize=1)` (latest-wins
  snapshot). Inference thread performs no display or sleep operations.

## Error handling & permissions

- **Hand lost:** Kalman coasts predict-only ≤10 frames; then HAND_LOST freezes
  the cursor and suppresses all gesture dispatch until re-acquisition.
- **Accessibility permission:** `CGEvent` injection silently no-ops without it.
  At `start`, check `AXIsProcessTrusted()`; print an actionable warning and
  continue (overlay remains useful) rather than hard-failing.
- **Camera / model load failure:** raise `PipelineError` with remediation
  (install, grant camera permission, network for first-run model download).
- **Config / Lark parse errors:** raise with the offending expression and
  location.
- **Test seam:** HID supports a `dry_run` / injected-`sender` path so reports
  are assertable headless; preserved from existing design.

## Testing

Headless-capable unit tests (run here); camera + live `CGEvent` validated
manually on-device with steps in the README.

- **test_kalman:** synthetic circular trajectory w/ Gaussian noise — Kalman RMSE
  < raw RMSE for CV and CA; convergence < 10 frames; CA outperforms CV on a
  high-acceleration trajectory; steady-state latency < 1 frame; dt-normalized
  momentum decay equal at 30fps and 60fps.
- **test_primitives:** fixture landmark arrays for each of the 10 classes →
  correct classification; `UNKNOWN` for ambiguous inputs; robustness margin —
  unambiguous fixtures still classify correctly under small landmark jitter.
  (Softmax confidence margin is a Stage 2 / classifier concern, deferred.)
- **test_sequence:** PINCH@200ms matches `max_hold_ms:300`; PINCH@400ms does
  not; `[FIST,SWIPE_RIGHT]`@300ms gap matches `max_sequence_gap_ms:400`;
  @600ms does not; PINCH alone does not fire immediately when a
  `[PINCH,SWIPE_RIGHT]` rule exists (waits for gap timeout).
- **test_dsl:** parse the example config → expected AST; `when:`/mode gating
  selects the right rules; malformed expressions raise clear errors.
- **test_calibration:** affine round-trip; 4-corner mapping accuracy.
- **test_hid:** dry-run report assertions; scroll momentum decay is frame-rate
  independent (30 vs 60fps equivalent).

## Hard constraints honored

No PyAutoGUI; no subprocess to osascript/xdotool/cliclick for input (shell
action is a user-configured action, not input injection); no filterpy (both
Kalman models from scratch); all gestures route through SequenceMatcher; no
hardcoded gesture→action maps in Python (all from YAML/Lark); no `time.sleep`
and no display blocking in the inference thread; Task API only (legacy
`mediapipe.solutions.hands` removed); dt-normalized momentum; `estimateAffine‑
Partial2D` (not `getPerspectiveTransform`).

## Out-of-environment validation

Camera capture, MediaPipe inference, and live `CGEvent` injection cannot run in
the build environment. Every subsystem is testable behind a seam (synthetic
landmarks, `dry_run` HID, injected timestamps) so logic is verified headless;
the live path is exercised on the user's Mac per documented steps.
