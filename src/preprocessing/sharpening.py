import cv2
import numpy as np
import os

# -------------------------
# Load Image
# -------------------------

image_path = r"dataset\genuine\sample.png"

image = cv2.imread(image_path)

if image is None:
    print("❌ Image not found!")
    exit()

print("\n===== IMAGE SHARPENING =====\n")

# -------------------------
# Create Output Folder
# -------------------------

output_folder = r"dataset\preprocessed"
os.makedirs(output_folder, exist_ok=True)

# -------------------------
# Sharpen Kernel
# -------------------------

kernel = np.array([
    [0, -1, 0],
    [-1, 5, -1],
    [0, -1, 0]
])

# -------------------------
# Apply Sharpening
# -------------------------

sharpened = cv2.filter2D(image, -1, kernel)

# -------------------------
# Save Image
# -------------------------

output_path = os.path.join(
    output_folder,
    "sample_sharpened.png"
)

success = cv2.imwrite(output_path, sharpened)

if success:
    print("✅ Image sharpened successfully!")
    print("Saved at:", output_path)
else:
    print("❌ Failed to save image.")