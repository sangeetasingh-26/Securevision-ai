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

print("\n===== NOISE REMOVAL =====\n")

# -------------------------
# Create Output Folder
# -------------------------

output_folder = r"dataset\preprocessed"
os.makedirs(output_folder, exist_ok=True)

# -------------------------
# Apply Non-Local Means Denoising
# -------------------------

denoised = cv2.fastNlMeansDenoisingColored(
    image,
    None,
    h=10,
    hColor=10,
    templateWindowSize=7,
    searchWindowSize=21
)

# -------------------------
# Save Image
# -------------------------

output_path = os.path.join(
    output_folder,
    "sample_denoised.png"
)

success = cv2.imwrite(output_path, denoised)

if success:
    print("✅ Noise removed successfully!")
    print("Saved at:", output_path)
else:
    print("❌ Failed to save image.")