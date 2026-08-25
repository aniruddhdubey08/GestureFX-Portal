import cv2
import numpy as np


def apply_xray(frame):
    """
    Strong high-contrast X-Ray / negative effect.
    """

    # ---------------------------------------------------------
    # Grayscale
    # ---------------------------------------------------------

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    # ---------------------------------------------------------
    # Strong contrast
    # ---------------------------------------------------------

    gray = cv2.equalizeHist(
        gray
    )

    # ---------------------------------------------------------
    # Edge detection
    # ---------------------------------------------------------

    edges = cv2.Canny(
        gray,
        30,
        100
    )

    # ---------------------------------------------------------
    # Invert image
    # ---------------------------------------------------------

    inverted = cv2.bitwise_not(
        gray
    )

    # ---------------------------------------------------------
    # Combine negative + edges
    # ---------------------------------------------------------

    result = cv2.addWeighted(
        inverted,
        0.75,
        edges,
        1.5,
        0
    )

    # ---------------------------------------------------------
    # Convert to blue-ish monochrome
    # ---------------------------------------------------------

    blue = result

    green = cv2.convertScaleAbs(
        result,
        alpha=0.65
    )

    red = cv2.convertScaleAbs(
        result,
        alpha=0.25
    )

    result = cv2.merge([
        blue,
        green,
        red
    ])

    return result