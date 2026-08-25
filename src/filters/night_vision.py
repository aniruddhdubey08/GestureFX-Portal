import cv2
import numpy as np


def apply_night_vision(frame):
    """
    Lightweight night-vision effect.
    """

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    # Increase contrast
    gray = cv2.convertScaleAbs(
        gray,
        alpha=1.35,
        beta=-20
    )

    # Green channel
    green = cv2.convertScaleAbs(
        gray,
        alpha=1.15,
        beta=0
    )

    blue = np.zeros_like(green)
    red = np.zeros_like(green)

    result = cv2.merge(
        [
            blue,
            green,
            red
        ]
    )

    # Subtle vignette
    height, width = gray.shape

    y, x = np.ogrid[
        :height,
        :width
    ]

    center_x = width / 2
    center_y = height / 2

    distance = (
        (x - center_x) ** 2
        +
        (y - center_y) ** 2
    )

    max_distance = (
        center_x ** 2
        +
        center_y ** 2
    )

    vignette = 1.0 - (
        distance /
        max_distance
    ) * 0.30

    vignette = np.clip(
        vignette,
        0.70,
        1.0
    )

    result = (
        result.astype(np.float32)
        *
        vignette[:, :, None]
    ).astype(np.uint8)

    return result