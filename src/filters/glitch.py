import cv2
import numpy as np


def apply_glitch(frame):
    """
    Lightweight RGB-channel glitch effect.
    """

    height, width = frame.shape[:2]

    result = frame.copy()

    shift = max(
        2,
        width // 120
    )

    # ---------------------------------------------------------
    # Split channels
    # ---------------------------------------------------------

    blue = frame[:, :, 0]
    green = frame[:, :, 1]
    red = frame[:, :, 2]

    # ---------------------------------------------------------
    # Shift channels horizontally
    # ---------------------------------------------------------

    blue_shifted = np.roll(
        blue,
        -shift,
        axis=1
    )

    red_shifted = np.roll(
        red,
        shift,
        axis=1
    )

    result[:, :, 0] = blue_shifted
    result[:, :, 1] = green
    result[:, :, 2] = red_shifted

    # ---------------------------------------------------------
    # Add subtle scan lines
    # ---------------------------------------------------------

    result[::6] = (
        result[::6] * 0.75
    ).astype(np.uint8)

    return result