import cv2
import os

# Load image
image_path = r"dataset\genuine\sample.png"

image = cv2.imread(image_path)

if image is None:
    print("❌ Image not found!")
    exit()

print("\n===== IMAGE RESIZE =====\n")

# Original dimensions
h, w = image.shape[:2]

print("Original Width :", w)
print("Original Height:", h)

# Target width
target_width = 800

# Calculate aspect ratio
aspect_ratio = target_width / w
target_height = int(h * aspect_ratio)

# Resize image
resized = cv2.resize(
    image,
    (target_width, target_height),
    interpolation=cv2.INTER_AREA
)

# Create output folder if it doesn't exist
output_folder = r"dataset\preprocessed"
os.makedirs(output_folder, exist_ok=True)

# Save image
output_path = os.path.join(output_folder, "sample_resized.png")

success = cv2.imwrite(output_path, resized)

if success:
    print("\nResized Width :", target_width)
    print("Resized Height:", target_height)
    print("\n✅ Image saved successfully!")
    print("Saved at:", output_path)
else:
    print("\n❌ Failed to save image.")