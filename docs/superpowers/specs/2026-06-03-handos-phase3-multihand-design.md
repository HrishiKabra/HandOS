# HandOS Phase 3 — Smoothing, Config UX & Two-Handed Control (Design)

Date: 2026-06-03
Status: Approved direction (user-confirmed); plans follow

## Context

Phase 1 (controller) + Phase 2 (observability/recording) are done and validated
on the user's Mac. The project's purpose is a **portfolio piece** (clean,
demo-able, publishable on GitHub/LinkedIn) — so the bar is reliability + polish +
a great demo, not a daily-driver product. The user asked for three improvements:
a smoother pointer, user-configurable gesture mappings (made discoverable), and
two-handed control (independent **and** combined), with cleaner default
mappings.

## Decisions (user-confirmed)
- **Pointer smoothing:** add a One-Euro filter as the cursor smoother (adaptive
  jitter removal), tune defaults, expose smoothing + deadzone in config.
- **Config:** gesture→action mapping is already fully config-driven (YAML +
  Lark). Add discoverability (`handos config`, first-run install of the default
  config) and a cleaner default gesture set.
- **Two hands:** both hands fully independent (simultaneous per-hand actions)
  **and** combined two-hand gestures. Cursor is arbitrated to one dominant hand
  (the only single-cursor limitation); all discrete actions fire per-hand.

## Plan order

### Plan A — Pointer smoothing (small, immediate)
- `handos/filters.py`: `OneEuroFilter` (per-axis), pure NumPy/math.
- `CursorTracker` gains a selectable smoother: `"oneeuro"` (new default for the
  cursor) or `"kalman"` (the existing AdaptiveKalman). Config exposes
  `smoothing` (method), `min_cutoff`, `beta`, `deadzone_px`.
- The AdaptiveKalman remains a tested, documented component (and the swipe/
  velocity path); the cursor path defaults to One-Euro for feel.

### Plan B — Config UX & cleaner defaults (small)
- `handos config`: open `~/.handos/handos.yaml` in `$EDITOR`, creating it from
  the bundled default on first run.
- First-run install: `start`/`config` copy the bundled default to
  `~/.handos/handos.yaml` if absent, so users edit a real file.
- A revised default gesture set favoring reliable, low-flicker gestures, plus
  the new `settings.cursor` smoothing block.
- README/docs updates for the config.

### Plan C — Two-handed (independent) (the architectural core)
- Pipeline: `num_hands=2`; `get_frame` returns up to two `Hand(handedness,
  landmarks)`. Handedness is normalized for the mirrored frame (so "Right" =
  the user's right hand).
- Engine becomes multi-hand: a per-hand `HandState` (recognizer, stabilizer,
  matcher, control + drag + scroll state, tracking) keyed by handedness. Each
  frame, every visible hand runs its own recognize→match→dispatch.
- DSL: rules gain an optional `hand: left|right|any` (default `any` → matches
  either hand independently). The parser validates it; the matcher/engine route
  rules to the right hand(s).
- Cursor arbitration: among hands whose control is `cursor`, the configured
  dominant hand (default right) drives the single OS cursor; switching owners
  resets the smoother to avoid a jump. Discrete actions (click/scroll/key) fire
  from whichever hand triggered them.
- Dispatcher refactor: action *effects* (click/key/shell/switch_mode, `when`
  gating, global mode) stay in the dispatcher; per-hand *control* state
  (cursor/scroll/drag) moves into the engine's `HandState`.

### Plan D — Combined two-hand gestures
- `TwoHandRecognizer`: given both hands' landmarks, emit combined primitives
  (e.g. `ZOOM_IN`/`ZOOM_OUT` from inter-hand pinch-distance change,
  `TWO_HAND_OPEN`, etc.).
- DSL `hand: both` rules match a combined matcher fed by the combined
  recognizer; actions dispatch normally (e.g. zoom → Cmd+Plus/Minus).

## Architecture fit & testability
- One-Euro filter, the per-hand engine, handedness normalization, the `hand:`
  DSL clause, cursor arbitration, and the combined recognizer are all unit-
  testable with synthetic landmarks. The live camera (`num_hands=2`) and the
  `$EDITOR` launch in `handos config` are validated on-device.
- No change to the Phase 1 hard constraints.

## Explicitly out of scope (still deferred)
The ONNX MLP classifier (Phase 4, optional) — not needed for the portfolio goal;
revisit only if the user wants the ML résumé bullet.
