import cv2
import numpy as np


def apply_neon(frame):
    """
    Lightweight neon/cyberpunk-style effect.

    Uses edge detection and color blending.
    """

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    # Detect strong edges
    edges = cv2.Canny(
        gray,
        70,
        150
    )

    # Make the edges glow
    glow = cv2.GaussianBlur(
        edges,
        (0, 0),
        2
    )

    # Create a colored neon layer
    neon = np.zeros_like(frame)

    neon[:, :, 0] = glow
    neon[:, :, 1] = edges
    neon[:, :, 2] = edges

    # Darken the original slightly
    dark = cv2.convertScaleAbs(
        frame,
        alpha=0.55,
        beta=0
    )

    # Add neon edges
    result = cv2.addWeighted(
        dark,
        1.0,
        neon,
        1.0,
        0
    )

    return result