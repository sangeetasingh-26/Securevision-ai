import easyocr
import cv2
import re

# Load EasyOCR only once
reader = easyocr.Reader(['en'], gpu=False)


def detect_fields(image_path):
    """
    Detect important Aadhaar fields.

    Returns dictionary containing
    bounding boxes of:
        Name
        DOB
        Gender
        Aadhaar Number
    """

    results = reader.readtext(image_path)

    fields = {
        "name": None,
        "dob": None,
        "gender": None,
        "aadhaar": None
    }

    for box, text, conf in results:

        text = text.strip()

        # ------------------------
        # DOB
        # ------------------------

        if "DOB" in text.upper():

            fields["dob"] = (box, text)

        # ------------------------
        # Gender
        # ------------------------

        elif text.lower() in ["male", "female"]:

            fields["gender"] = (box, text)

        # ------------------------
        # Aadhaar Number
        # ------------------------

        elif re.fullmatch(r"\d{4}\s\d{4}\s\d{4}", text):

            fields["aadhaar"] = (box, text)

        # ------------------------
        # Name
        # ------------------------

        elif (
            len(text.split()) >= 2
            and conf > 0.5
            and "government" not in text.lower()
            and "india" not in text.lower()
        ):

            if fields["name"] is None:
                fields["name"] = (box, text)

    return fields