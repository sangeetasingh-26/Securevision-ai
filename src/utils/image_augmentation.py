import cv2
import numpy as np
import random
import tempfile
import os


def adjust_brightness(image):
    alpha = random.uniform(0.95, 1.08)
    beta = random.randint(-12, 12)

    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)


def adjust_contrast(image):
    alpha = random.uniform(0.9, 1.15)

    return cv2.convertScaleAbs(image, alpha=alpha, beta=0)


def gaussian_blur(image):
    kernel = random.choice([3, 5])

    return cv2.GaussianBlur(image, (kernel, kernel), 0)


def add_noise(image):

    noise = np.random.normal(
        0,
        8,
        image.shape
    ).astype(np.float32)

    image = image.astype(np.float32)

    noisy = image + noise

    noisy = np.clip(noisy, 0, 255)

    return noisy.astype(np.uint8)


def rotate_image(image):

    h, w = image.shape[:2]

    angle = random.uniform(-2, 2)

    matrix = cv2.getRotationMatrix2D(
        (w / 2, h / 2),
        angle,
        1.0
    )

    return cv2.warpAffine(
        image,
        matrix,
        (w, h),
        borderMode=cv2.BORDER_REPLICATE
    )



def perspective_transform(image):

    h, w = image.shape[:2]

    pts1 = np.float32([
        [0, 0],
        [w, 0],
        [0, h],
        [w, h]
    ])

    shift = 6

    pts2 = np.float32([
        [random.randint(0, shift), random.randint(0, shift)],
        [w-random.randint(0, shift), random.randint(0, shift)],
        [random.randint(0, shift), h-random.randint(0, shift)],
        [w-random.randint(0, shift), h-random.randint(0, shift)]
    ])

    matrix = cv2.getPerspectiveTransform(
        pts1,
        pts2
    )

    return cv2.warpPerspective(
        image,
        matrix,
        (w, h)
    )


def jpeg_compression(image):
    import cv2
    import random

    quality = random.randint(60,95)

    success, encoded = cv2.imencode(
        ".jpg",
        image,
        [cv2.IMWRITE_JPEG_QUALITY, quality]
    )

    if not success:
        return image

    compressed = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

    return compressed