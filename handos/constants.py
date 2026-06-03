from __future__ import annotations

from pathlib import Path


HANDOS_DIR_NAME = ".handos"
CONFIG_FILENAME = "handos.yaml"
CALIBRATION_FILENAME = "calibration.json"

DEFAULT_CAMERA_WIDTH = 1280
DEFAULT_CAMERA_HEIGHT = 720
DEFAULT_TARGET_FPS = 30
DEFAULT_SCREEN_SIZE = (1920, 1080)

DEFAULT_CURSOR_SPEED = 1.0
DEFAULT_CURSOR_PROCESS_NOISE = 0.01
DEFAULT_CURSOR_MEASUREMENT_NOISE = 0.1
DEFAULT_CURSOR_DEAD_ZONE = 0.0
DEFAULT_KALMAN_DT = 1 / DEFAULT_TARGET_FPS
DEFAULT_KALMAN_DEAD_ZONE = 0.002
DEFAULT_CURSOR_LANDMARK = 8

CALIBRATION_SAMPLES_PER_TARGET = 5
CALIBRATION_TARGET_MARGIN_RATIO = 0.08

# Signal core (Plan 1)
DEFAULT_VELOCITY_THRESHOLD = 0.35  # normalized-units/sec; CV below, CA at/above
DEFAULT_PROCESS_NOISE = 1.0
DEFAULT_MEASUREMENT_NOISE = 0.01
DEFAULT_DEADZONE_PX = 3.0
DEFAULT_INITIAL_VELOCITY_VARIANCE = 1000.0
DEFAULT_MOMENTUM_DECAY = 0.85           # per (1/30)s reference tick
DEFAULT_MOMENTUM_DURATION_S = 0.4
DEFAULT_MOMENTUM_MIN_SPEED = 0.5        # px/tick; stop momentum below this
MODEL_DT_REFERENCE = 1.0 / 30.0

# Recognition core (Plan 2)
DEFAULT_PINCH_THRESHOLD = 0.05          # raw normalized thumb-index tip distance
DEFAULT_FINGER_EXTEND_RATIO = 1.1       # tip_dist > pip_dist * ratio
DEFAULT_THUMB_EXTEND_RATIO = 1.2
DEFAULT_SWIPE_VELOCITY = 1.8            # normalized wrist units / sec
DEFAULT_SWIPE_MIN_TRAVEL = 0.12         # normalized units within the window
DEFAULT_SEQUENCE_GAP_MS = 400.0
DEFAULT_RECOGNITION_MODE = "default"


# Integration (Plan 3)
MODELS_DIR_NAME = "models"
HAND_LANDMARKER_FILENAME = "hand_landmarker.task"
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_OVERLAY_FPS = 15
DEFAULT_COAST_FRAMES = 10
# Temporal debounce for primitive detection: a primitive must persist this many
# consecutive frames to become active, and be absent this many to deactivate.
# Suppresses single-frame flicker (e.g. POINT briefly reading as L_SHAPE).
DEFAULT_STABILIZE_ON_FRAMES = 2
DEFAULT_STABILIZE_OFF_FRAMES = 3


TRACES_FILENAME = "traces.db"

# Smoothing / One-Euro filter (Plan 3, Phase 3)
DEFAULT_CURSOR_SMOOTHING = "oneeuro"
DEFAULT_ONEEURO_MIN_CUTOFF = 1.0
DEFAULT_ONEEURO_BETA = 0.5
DEFAULT_ONEEURO_D_CUTOFF = 1.0

# Check command (Plan B)
DEFAULT_FPS_BENCHMARK_SECONDS = 5.0
DEFAULT_MIN_FPS = 20.0

# Rich stats HUD (Plan C)
DEFAULT_HUD_FPS = 5


def default_handos_dir() -> Path:
    return Path.home() / HANDOS_DIR_NAME


def default_config_path() -> Path:
    return default_handos_dir() / CONFIG_FILENAME


def default_calibration_path() -> Path:
    return default_handos_dir() / CALIBRATION_FILENAME


def default_models_dir():
    return default_handos_dir() / MODELS_DIR_NAME


def default_traces_path() -> Path:
    return default_handos_dir() / TRACES_FILENAME


__all__ = [
    "CALIBRATION_FILENAME",
    "CALIBRATION_SAMPLES_PER_TARGET",
    "CALIBRATION_TARGET_MARGIN_RATIO",
    "CONFIG_FILENAME",
    "DEFAULT_CAMERA_HEIGHT",
    "DEFAULT_CAMERA_WIDTH",
    "DEFAULT_CURSOR_DEAD_ZONE",
    "DEFAULT_CURSOR_LANDMARK",
    "DEFAULT_CURSOR_MEASUREMENT_NOISE",
    "DEFAULT_CURSOR_PROCESS_NOISE",
    "DEFAULT_CURSOR_SPEED",
    "DEFAULT_DEADZONE_PX",
    "DEFAULT_FINGER_EXTEND_RATIO",
    "DEFAULT_INITIAL_VELOCITY_VARIANCE",
    "DEFAULT_KALMAN_DEAD_ZONE",
    "DEFAULT_KALMAN_DT",
    "DEFAULT_MEASUREMENT_NOISE",
    "DEFAULT_MOMENTUM_DECAY",
    "DEFAULT_MOMENTUM_DURATION_S",
    "DEFAULT_MOMENTUM_MIN_SPEED",
    "DEFAULT_PINCH_THRESHOLD",
    "DEFAULT_PROCESS_NOISE",
    "DEFAULT_RECOGNITION_MODE",
    "DEFAULT_SCREEN_SIZE",
    "DEFAULT_SEQUENCE_GAP_MS",
    "DEFAULT_SWIPE_MIN_TRAVEL",
    "DEFAULT_SWIPE_VELOCITY",
    "DEFAULT_TARGET_FPS",
    "DEFAULT_THUMB_EXTEND_RATIO",
    "DEFAULT_VELOCITY_THRESHOLD",
    "HANDOS_DIR_NAME",
    "MODEL_DT_REFERENCE",
    "default_calibration_path",
    "default_config_path",
    "default_handos_dir",
    "default_models_dir",
    "DEFAULT_COAST_FRAMES",
    "DEFAULT_OVERLAY_FPS",
    "DEFAULT_STABILIZE_OFF_FRAMES",
    "DEFAULT_STABILIZE_ON_FRAMES",
    "HAND_LANDMARKER_FILENAME",
    "HAND_LANDMARKER_URL",
    "MODELS_DIR_NAME",
    "TRACES_FILENAME",
    "default_traces_path",
    "DEFAULT_FPS_BENCHMARK_SECONDS",
    "DEFAULT_MIN_FPS",
    "DEFAULT_HUD_FPS",
    "DEFAULT_CURSOR_SMOOTHING",
    "DEFAULT_ONEEURO_MIN_CUTOFF",
    "DEFAULT_ONEEURO_BETA",
    "DEFAULT_ONEEURO_D_CUTOFF",
]
