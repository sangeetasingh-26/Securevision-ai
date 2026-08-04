import qrcode
import random
import numpy as np
import cv2


def generate_fake_qr(size=220):
    """
    Generate a fake QR image and return:
    qr_image, fake_aadhaar
    """

    fake_aadhaar = (
        f"{random.randint(1000,9999)} "
        f"{random.randint(1000,9999)} "
        f"{random.randint(1000,9999)}"
    )

    qr_data = f"""
AADHAAR:{fake_aadhaar}
NAME:Fake Person
DOB:01/01/2000
"""

    qr = qrcode.QRCode(
        version=2,
        error_correction=qrcode.constants.ERROR_CORRECT_H,
        box_size=8,
        border=0
    )

    qr.add_data(qr_data)
    qr.make(fit=True)

    qr_image = qr.make_image(
        fill_color="black",
        back_color="white"
    )

    qr_image = np.array(qr_image.convert("RGB"))

    qr_image = cv2.resize(
        qr_image,
        (size, size)
    )

    return qr_image, fake_aadhaar