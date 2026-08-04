import cv2

def apply(image):

    quality = 30

    _,enc = cv2.imencode(
        ".jpg",
        image,
        [int(cv2.IMWRITE_JPEG_QUALITY),quality]
    )

    img = cv2.imdecode(enc,1)

    return img