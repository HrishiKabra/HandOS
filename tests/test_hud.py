from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest


def make_landmarks(
    *,
    index: tuple[float, float],
    middle: tuple[float, float] = (0.0, 0.0),
) -> list[tuple[float, float, float]]:
    points = [(0.0, 0.0, 0.0) for _ in range(21)]
    points[8] = (index[0], index[1], 0.0)
    points[12] = (middle[0], middle[1], 0.0)
    return points


def make_object_landmarks(
    *,
    index: tuple[float, float],
    middle: tuple[float, float],
) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(x=x, y=y, z=z)
        for x, y, z in make_landmarks(index=index, middle=middle)
    ]


def test_hud_builds_rgb_thumbnail_ppm_from_bgr_frame():
    from handos.hud import _frame_to_ppm

    frame = np.array(
        [
            [[0, 0, 255], [0, 255, 0]],
            [[255, 0, 0], [255, 255, 255]],
        ],
        dtype=np.uint8,
    )

    ppm, width, height = _frame_to_ppm(frame, max_width=8, max_height=8)

    assert width == 2
    assert height == 2
    assert ppm.startswith(b"P6\n2 2\n255\n")
    assert ppm.endswith(
        bytes(
            [
                255,
                0,
                0,
                0,
                255,
                0,
                0,
                0,
                255,
                255,
                255,
                255,
            ],
        ),
    )


def test_hud_maps_landmarks_to_thumbnail_points():
    from handos.hud import _landmark_canvas_points

    points = _landmark_canvas_points(
        make_object_landmarks(index=(0.25, 0.50), middle=(0.75, 0.25)),
        width=320,
        height=180,
    )

    assert len(points) == 21
    assert points[8] == pytest.approx((80.0, 90.0))
    assert points[12] == pytest.approx((240.0, 45.0))
