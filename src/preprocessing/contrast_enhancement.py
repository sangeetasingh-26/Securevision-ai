import cv2
import os

# -------------------------
# Load Image
# -------------------------

image_path = r"dataset\genuine\sample.png"

image = cv2.imread(image_path)

if image is None:
    print("❌ Image not found!")
    exit()

print("\n===== CONTRAST ENHANCEMENT (CLAHE) =====\n")

# -------------------------
# Create Output Folder
# -------------------------

output_folder = r"dataset\preprocessed"
os.makedirs(output_folder, exist_ok=True)

# -------------------------
# Convert to LAB Color Space
# -------------------------

lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

l, a, b = cv2.split(lab)

# -------------------------
# Apply CLAHE
# -------------------------

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8,8)
)

l = clahe.apply(l)

# Merge channels

enhanced_lab = cv2.merge((l, a, b))

enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

# -------------------------
# Save Image
# -------------------------

output_path = os.path.join(
    output_folder,
    "sample_contrast.png"
)

success = cv2.imwrite(output_path, enhanced)

if success:
    print("✅ Contrast enhanced successfully!")
    print("Saved at:", output_path)
else:
    print("❌ Failed to save image.")