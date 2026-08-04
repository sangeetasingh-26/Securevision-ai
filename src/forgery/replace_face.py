import os
import random
import cv2
import numpy as np

FACE_FOLDER = "dataset/fake_faces"


def replace_face(document, face_box):

    if face_box is None:
        return document

    x, y, w, h = face_box

    faces = [
        f for f in os.listdir(FACE_FOLDER)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    if len(faces) == 0:
        return document

    face_path = os.path.join(
        FACE_FOLDER,
        random.choice(faces)
    )

    new_face = cv2.imread(face_path)

    if new_face is None:
        return document

    # Resize
    new_face = cv2.resize(new_face, (w, h))

    # Region of original image
    roi = document[y:y+h, x:x+w]

    # ----------------------------
    # Brightness Matching
    # ----------------------------

    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    face_gray = cv2.cvtColor(new_face, cv2.COLOR_BGR2GRAY)

    roi_mean = np.mean(roi_gray)
    face_mean = np.mean(face_gray)

    if face_mean > 0:
        scale = roi_mean / face_mean
        new_face = np.clip(
            new_face * scale,
            0,
            255
        ).astype(np.uint8)

    # ----------------------------
    # Smooth Mask
    # ----------------------------

    mask = np.zeros((h, w), dtype=np.uint8)

    cv2.ellipse(
        mask,
        (w//2, h//2),
        (w//2-2, h//2-2),
        0,
        0,
        360,
        255,
        -1
    )

    mask = cv2.GaussianBlur(
        mask,
        (31,31),
        0
    )

    alpha = mask.astype(np.float32)/255

    alpha = alpha[:, :, np.newaxis]

    blended = (
        alpha * new_face +
        (1-alpha) * roi
    )

    document[y:y+h, x:x+w] = blended.astype(np.uint8)

    return document