import cv2
import random

def apply(image):

    img = image.copy()

    h, w = img.shape[:2]

    rw = random.randint(max(40, w // 8), max(60, w // 4))
    rh = random.randint(max(20, h // 12), max(40, h // 6))

    x = random.randint(0, w - rw)
    y = random.randint(0, h - rh)

    roi = img[y:y+rh, x:x+rw]

    roi = cv2.GaussianBlur(roi, (31,31), 0)

    img[y:y+rh, x:x+rw] = roi

    return img