# HandOS Phase 1 Kalman Design

## Scope

Phase 1 establishes the Python project scaffold and implements the signal-processing layer only. It builds and verifies:

- `handos/kalman.py`
- `kalman_benchmark.py`
- `tests/test_kalman.py`
- `pyproject.toml`
- a small package initializer

This phase does not implement virtual HID, MediaPipe camera capture, cursor mapping, gesture runtime, calibration, or HUD. Those layers remain separate implementation phases so each layer can be verified before the next layer depends on it.

## Architecture

`FingertipKalman` owns a four-state constant-velocity Kalman filter with state vector `[x, y, vx, vy]`. Public coordinates are normalized camera coordinates in `[0, 1]`. The class exposes the requested methods:

```python
class FingertipKalman:
    def __init__(
        self,
        process_noise: float,
        measurement_noise: float,
        dt: float,
        *,
        dead_zone_threshold: float = 0.002,
    )
    def update(self, x: float, y: float, timestamp: float) -> tuple[float, float]
    def predict(self) -> tuple[float, float]
    def reset(self) -> None
```

The constructor keeps the requested three required arguments and adds one optional keyword-only dead-zone setting for testability and later cursor configuration. It accepts default noise and fallback `dt`. `update()` computes real `dt` from the timestamp after the first observation. `predict()` returns the one-frame-ahead predicted position without consuming a measurement.

## Filter Model

The state transition matrix is:

```text
F = [[1, 0, dt, 0 ],
     [0, 1, 0,  dt],
     [0, 0, 1,  0 ],
     [0, 0, 0,  1 ]]
```

The observation matrix is:

```text
H = [[1, 0, 0, 0],
     [0, 1, 0, 0]]
```

Process noise `Q` is derived from the configured scalar process noise and current `dt`. Measurement noise `R` is based on the configured scalar measurement noise and adjusted adaptively per update.

The adaptive measurement-noise rule uses the innovation magnitude. Large innovations temporarily increase `R` to avoid snapping to noisy observations during fast motion; small innovations reduce `R` toward the baseline for tighter still-hand tracking. The implementation exposes stable constants for the innovation thresholds and min/max scaling instead of scattering magic numbers.

## Dead Zone

The filter applies a polar dead zone in velocity space after the update step. If `sqrt(vx^2 + vy^2) < dead_zone_threshold`, velocity is zeroed and the predicted cursor position is locked to the current filtered position. The threshold has a conservative normalized default; later cursor code can convert pixel-configured dead zones to normalized camera space and pass it as the optional keyword-only constructor argument.

## Benchmark

`kalman_benchmark.py` can run without recorded data by generating a deterministic synthetic path with noise, still segments, and motion segments. It can also accept a JSON or CSV sequence of recorded landmark points later.

The benchmark compares:

- raw observed path
- EMA-smoothed path
- Kalman one-frame prediction

It reports RMS jitter and lag metrics side by side, then plots the three paths with matplotlib. Jitter is measured on still segments. Lag is measured against the clean synthetic path during motion. For recorded data without ground truth, the script reports jitter and path smoothness metrics and labels lag as unavailable.

## Testing

`tests/test_kalman.py` verifies behavior at the API boundary:

- convergence toward repeated measurements
- timestamp-based `dt` updates, rather than assuming fixed frame rate
- one-frame prediction advances along estimated velocity
- dead zone zeros small velocity and prevents drift
- reset clears state and allows clean reinitialization
- adaptive measurement noise changes scale for small vs large innovations

Tests use deterministic inputs and do not require MediaPipe, OpenCV, HID access, or a camera.

## Error Handling

`FingertipKalman` validates numeric configuration values at construction. Negative noise, non-positive fallback `dt`, non-finite measurements, and non-monotonic timestamps raise clear `ValueError`s. This keeps bad input from silently corrupting state.

The benchmark validates input files and gives explicit errors for unsupported formats, missing columns, malformed records, and empty sequences.

## Future Integration

Later phases will use `FingertipKalman` inside `cursor.py`, where camera-space coordinates are mapped through calibration before converting predicted positions into HID relative deltas. Runtime config values from `handos.yaml` will feed the filter constructor, but Phase 1 keeps the filter independent of YAML parsing so it remains unit-testable.
