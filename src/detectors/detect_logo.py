import cv2

# Path to the logo template
LOGO_TEMPLATE = "assets/logo_template.png"


def detect_logo(image_path, threshold=0.45):
    """
    Detect whether the Aadhaar logo is present using template matching.

    Returns:
        True  -> Logo Found
        False -> Logo Missing
    """

    # Load uploaded image
    image = cv2.imread(image_path)

    # Load logo template
    template = cv2.imread(LOGO_TEMPLATE)

    if image is None or template is None:
        return False

    # Convert both to grayscale
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_template = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)

    # Template matching
    result = cv2.matchTemplate(
        gray_image,
        gray_template,
        cv2.TM_CCOEFF_NORMED
    )

    _, max_val, _, _ = cv2.minMaxLoc(result)

    print("Logo Match Score:", max_val)

    return max_val >= threshold