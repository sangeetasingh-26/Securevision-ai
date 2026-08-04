import cv2

# Load image
image_path = r"dataset\genuine\sample.png"
img = cv2.imread(image_path)

print("\n===== QR VERIFICATION =====\n")

if img is None:
    print("✗ Image not found")
    exit()

# Create QR detector
detector = cv2.QRCodeDetector()

# Detect and decode
data, points, _ = detector.detectAndDecode(img)

if data:
    print("✓ QR Code Found")
    print("\nQR DATA:\n")
    print(data)
else:
    print("✗ No QR Code Found")