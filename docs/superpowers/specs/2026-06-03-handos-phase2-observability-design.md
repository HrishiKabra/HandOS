# HandOS Phase 2 — Observability & Recording (Design)

Date: 2026-06-03
Status: Approved direction (user delegated); plans follow

## Context

Phase 1 (signal core, recognition core, integration) is complete and validated
on-device (Apple M3). The user is actively using the tool and tuning it. The two
deferred directions they want are (a) the ONNX MLP classifier and (b) loop
polish (HUD, telemetry, `check`).

## Sequencing decision

**Observability & recording first, classifier second.** Rationale:
1. The classifier needs training data, and the **recording system is that data
   source** — recording is a prerequisite, not a parallel track.
2. The user is actively using the tool; telemetry / `benchmark` / `check` give
   immediate "is it working / performing well?" feedback.
3. The classifier's libraries (`onnxruntime`, PyTorch) and recording's `h5py`
   are not available in the build/test environment. Telemetry (SQLite, stdlib),
   `benchmark`, `check`, and the Rich HUD ARE fully testable here, so they ship
   at Phase 1's quality bar. Training runs on the user's Mac.

## Phase 2 scope (this design), in plan order

### Plan A — Telemetry & benchmark (fully testable here)
- `handos/telemetry.py`: a `TraceWriter` that appends structured gesture-event
  traces to SQLite at `~/.handos/traces.db`. Schema per the spec:
  `gesture, confidence, kalman_lag_ms, action_fired, dispatch_latency_ms,
  timestamp`. Injectable db path; safe to no-op if disabled.
- Engine emits a trace on every dispatched action (and optionally every frame's
  recognized gesture). Wiring is behind an injected writer so the engine stays
  testable without a real DB.
- `handos benchmark`: reads `traces.db` and prints Kalman jitter stats, gesture
  counts/accuracy proxy, and p50/p95 dispatch latency.

### Plan B — `handos check` (testable logic; live probes on-device)
- Verify and print status for: Camera permission (attempt capture, catch
  denial), Accessibility (`AXIsProcessTrusted()` via AppKit), Screen Recording
  (attempt `CGDisplayCreateImage`/`CGWindowListCreateImage`, check result), and
  a MediaPipe ~5s fps benchmark — warn if below 20fps.
- Each probe is a small injectable function; the orchestration/printing is
  unit-tested with fake probes. The real probes run on-device.

### Plan C — Rich HUD as Thread 3 (rich available)
- Wire the user's kept `hud.py` (or a Rich-based terminal HUD) as Thread 3
  (~5fps): current mode, last gesture, Kalman stats, fps — pulling from a
  non-blocking queue. The inference thread still never blocks. `handos start`
  gets an optional `--hud` flag (or on by default, overlay via `--debug`).

### Plan D — Recording (HDF5 behind a seam)
- `handos/recording.py`: `handos record --output session.hdf5` captures raw
  landmarks + timestamps (+ optional gesture label); `handos replay --input
  session.hdf5` replays through the engine without a webcam.
- Storage is behind a `RecordingStore` interface: an `H5RecordingStore`
  (h5py, on-device) and an in-memory/`.npz` store used for tests. The
  record/replay orchestration (buffer frames, feed engine on replay) is tested
  with the in-memory store; the HDF5 adapter is thin and validated on-device.

## Deferred to Phase 3 (classifier)
Stage-2 MLP classifier (63-dim landmarks → 10 classes) trained from HDF5
recordings, exported to ONNX, inference via `onnxruntime` Core ML on Apple
Silicon, with softmax-confidence gating. Replaces/augments the geometry
recognizer. Built once Plan D gives a recording format and the user can capture
data; training and ONNX export run on the user's Mac.

## Architecture fit
- Telemetry and recording attach to the existing `InferenceEngine` via injected
  collaborators (writer / store), preserving the testable-seam pattern.
- New CLI commands (`benchmark`, `check`, `record`, `replay`) extend
  `handos/main.py`'s Click group; `start` gains HUD/telemetry wiring.
- No change to the Phase 1 hard constraints (no banned input libs, Task API,
  CGEvent, etc.).

## Testing
Plans A–C are fully unit-tested in the build environment (SQLite, rich, fake
probes). Plan D tests the record/replay logic via an in-memory store; the h5py
adapter and the live `check` probes are validated on the user's Mac. Each plan
ends green on its own test files and the full suite.
