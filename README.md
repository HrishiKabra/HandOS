# HandOS

HandOS is a hand-gesture laptop controller. It turns camera landmarks into
gesture actions and cursor movement through a small set of explicit layers:

- `handos.pipeline`: camera frames and MediaPipe hand landmarks.
- `handos.kalman`: normalized fingertip smoothing and prediction.
- `handos.calibration`: camera-to-screen perspective calibration.
- `handos.cursor`: calibrated cursor deltas sent through HID.
- `handos.runtime`: YAML gesture parsing, primitive detection, and actions.
- `handos.hid_device`: virtual mouse, keyboard, and consumer-control reports.
- `handos.cli`: start, calibrate, validate, benchmark, and record commands.

The HID layer is real HID plumbing, not desktop automation. On macOS it uses
`IOHIDUserDevice` through PyObjC. HandOS deliberately avoids PyAutoGUI,
xdotool, AppleScript cursor hacks, and similar screen-control shortcuts.
Linux HID output is not implemented yet.

## Install

```bash
python -m pip install -e ".[dev]"
```

Camera tracking requires OpenCV and MediaPipe. macOS HID output requires
`pyobjc-framework-IOKit`; dry-run mode works without opening an OS device.

## Validate Config

```bash
handos validate --config handos.yaml
```

If `--config` is omitted, HandOS looks for `handos.yaml` in the current
directory, then `~/.handos/handos.yaml`.

## Benchmark Smoothing

```bash
handos benchmark --no-show --output /tmp/handos-kalman.png
```

Benchmark flags are delegated to `kalman_benchmark.py`.

## Dry-Run Start

```bash
handos start --dry-run --no-hud --config handos.yaml
```

Dry-run opens the camera and runtime loop but keeps HID reports in memory
instead of sending them to the operating system.

## Calibration

```bash
handos calibrate --output ~/.handos/calibration.json
```

Calibration records four screen targets and saves a 3x3 perspective matrix.
Without a saved calibration, cursor tracking falls back to normalized
camera coordinates scaled to the default screen size.

## Limitations

- Only one hand is tracked by the pipeline.
- Interactive calibration is intentionally minimal.
- The HUD is a lightweight status overlay, not a control surface.
- Linux virtual HID support still needs a uinput or HID gadget backend.
