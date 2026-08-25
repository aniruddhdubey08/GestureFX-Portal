import cv2
import numpy as np


def apply_cyberpunk(frame):
    """
    Strong cyberpunk / futuristic effect.
    """

    # ---------------------------------------------------------
    # Boost contrast
    # ---------------------------------------------------------

    enhanced = cv2.convertScaleAbs(
        frame,
        alpha=1.35,
        beta=-20
    )

    # ---------------------------------------------------------
    # Create neon color layers
    # ---------------------------------------------------------

    b, g, r = cv2.split(enhanced)

    # Cyan layer
    cyan = cv2.merge([
        b,
        g,
        np.zeros_like(r)
    ])

    # Magenta layer
    magenta = cv2.merge([
        np.zeros_like(b),
        np.zeros_like(g),
        r
    ])

    # ---------------------------------------------------------
    # Strong edge detection
    # ---------------------------------------------------------

    gray = cv2.cvtColor(
        enhanced,
        cv2.COLOR_BGR2GRAY
    )

    edges = cv2.Canny(
        gray,
        40,
        110
    )

    # Make edges brighter
    edges = cv2.dilate(
        edges,
        np.ones((2, 2), np.uint8),
        iterations=1
    )

    edges = cv2.GaussianBlur(
        edges,
        (0, 0),
        1.2
    )

    # ---------------------------------------------------------
    # Neon edge layer
    # ---------------------------------------------------------

    edge_layer = np.zeros_like(
        frame
    )

    edge_layer[:, :, 0] = edges
    edge_layer[:, :, 1] = edges // 2
    edge_layer[:, :, 2] = edges

    # ---------------------------------------------------------
    # Combine colors
    # ---------------------------------------------------------

    result = cv2.addWeighted(
        cyan,
        0.8,
        magenta,
        0.8,
        0
    )

    result = cv2.addWeighted(
        result,
        1.0,
        edge_layer,
        1.2,
        0
    )

    # ---------------------------------------------------------
    # Add scanline effect
    # ---------------------------------------------------------

    result[::5] = (
        result[::5].astype(np.float32)
        * 0.75
    ).astype(np.uint8)

    return result