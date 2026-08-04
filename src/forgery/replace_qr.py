import cv2
import qrcode
import numpy as np
from PIL import Image


def replace_qr(document, qr_box, data):

    if qr_box is None:
        return document

    x, y, w, h = qr_box

    img_h, img_w = document.shape[:2]

    # Keep QR inside image boundaries
    if x < 0:
        x = 0
    if y < 0:
        y = 0

    if x + w > img_w:
        w = img_w - x

    if y + h > img_h:
        h = img_h - y

    if w <= 0 or h <= 0:
        return document

    qr = qrcode.make(data)
    qr = qr.convert("RGB")
    qr = qr.resize((w, h), Image.LANCZOS)

    qr = cv2.cvtColor(
        np.array(qr),
        cv2.COLOR_RGB2BGR
    )

    document[y:y+h, x:x+w] = qr

    return document