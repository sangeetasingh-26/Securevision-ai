import cv2

# Load Aadhaar image
image_path = r"dataset\genuine\sample.png"

img = cv2.imread(image_path)

if img is None:
    print("❌ Image not found")
    exit()

height, width, channels = img.shape

print("\n===== LAYOUT VERIFICATION =====\n")

print("Image Width :", width)
print("Image Height:", height)

# -----------------------------
# PHOTO REGION (DigiLocker Aadhaar)
# -----------------------------
photo_region = (
    int(width * 0.02),   # x1
    int(height * 0.20),  # y1
    int(width * 0.14),   # x2
    int(height * 0.50)   # y2
)

# -----------------------------
# DIGILOCKER / QR REGION
# -----------------------------
qr_region = (
    int(width * 0.68),   # x1
    int(height * 0.18),  # y1
    int(width * 0.93),   # x2
    int(height * 0.40)   # y2
)

print("\nPhoto Region:")
print(photo_region)

print("\nQR/DigiLocker Region:")
print(qr_region)

# Draw photo region (Green)
cv2.rectangle(
    img,
    (photo_region[0], photo_region[1]),
    (photo_region[2], photo_region[3]),
    (0, 255, 0),
    2
)

# Draw QR/DigiLocker region (Blue)
cv2.rectangle(
    img,
    (qr_region[0], qr_region[1]),
    (qr_region[2], qr_region[3]),
    (255, 0, 0),
    2
)

# Save result
cv2.imwrite("layout_output.png", img)

print("\n✓ Layout image saved as layout_output.png")