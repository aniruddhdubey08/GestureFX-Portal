import cv2


def apply_thermal(
    frame
):
    """
    Convert the entire frame into a thermal-style image.

    This does not modify the original frame.
    """

    # ---------------------------------------------------------
    # Grayscale
    # ---------------------------------------------------------

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    # ---------------------------------------------------------
    # Slight contrast enhancement
    # ---------------------------------------------------------

    gray = cv2.convertScaleAbs(
        gray,
        alpha=1.15,
        beta=0
    )

    # ---------------------------------------------------------
    # Thermal color map
    # ---------------------------------------------------------

    thermal = cv2.applyColorMap(
        gray,
        cv2.COLORMAP_JET
    )

    return thermal