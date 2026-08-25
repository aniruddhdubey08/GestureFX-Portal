import cv2


def apply_comic(frame):
    """
    Lightweight comic-book style effect.
    """

    # ---------------------------------------------------------
    # Smooth colors
    # ---------------------------------------------------------

    smooth = cv2.bilateralFilter(
        frame,
        7,
        50,
        50
    )

    # ---------------------------------------------------------
    # Convert to grayscale
    # ---------------------------------------------------------

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    # ---------------------------------------------------------
    # Detect edges
    # ---------------------------------------------------------

    edges = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        9,
        7
    )

    # ---------------------------------------------------------
    # Combine
    # ---------------------------------------------------------

    edges = cv2.cvtColor(
        edges,
        cv2.COLOR_GRAY2BGR
    )

    comic = cv2.bitwise_and(
        smooth,
        edges
    )

    return comic