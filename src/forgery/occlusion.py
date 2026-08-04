import cv2
import random

def apply(image):

    img = image.copy()

    h, w = img.shape[:2]

    # Rectangle size (10–25% of image)
    rect_w = random.randint(max(20, w // 10), max(30, w // 4))
    rect_h = random.randint(max(20, h // 15), max(30, h // 8))

    # Random position
    x = random.randint(0, w - rect_w)
    y = random.randint(0, h - rect_h)

    color = random.choice([
        (255,255,255),
        (0,0,0)
    ])

    cv2.rectangle(
        img,
        (x,y),
        (x+rect_w,y+rect_h),
        color,
        -1
    )

    return img