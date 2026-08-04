import cv2
import os

# ----------------------------
# Load Image
# ----------------------------

image_path = r"dataset\genuine\sample.png"

image = cv2.imread(image_path)

if image is None:
    print("❌ Image not found!")
    exit()

print("\n===== COLOR CONVERSION =====\n")

# Create output folder
output_folder = r"dataset\preprocessed"
os.makedirs(output_folder, exist_ok=True)

# ----------------------------
# Convert BGR → RGB
# ----------------------------

rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# ----------------------------
# Convert BGR → Grayscale
# ----------------------------

gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# ----------------------------
# Save Images
# ----------------------------

rgb_path = os.path.join(output_folder, "sample_rgb.png")
gray_path = os.path.join(output_folder, "sample_gray.png")

cv2.imwrite(rgb_path, cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR))
cv2.imwrite(gray_path, gray_image)

print("Original Shape :", image.shape)
print("RGB Shape      :", rgb_image.shape)
print("Gray Shape     :", gray_image.shape)

print("\n✅ RGB Image Saved")
print(rgb_path)

print("\n✅ Grayscale Image Saved")
print(gray_path)