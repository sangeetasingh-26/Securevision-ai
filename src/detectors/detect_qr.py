import cv2

def detect_qr(image):

    detector = cv2.QRCodeDetector()

    data, points, _ = detector.detectAndDecode(image)

    if points is None:
        return None

    points = points[0]

    x = int(min(points[:,0]))
    y = int(min(points[:,1]))

    w = int(max(points[:,0]) - x)
    h = int(max(points[:,1]) - y)

    return (x, y, w, h)