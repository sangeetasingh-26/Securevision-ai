import os
import cv2
import albumentations as A
from tqdm import tqdm

# ==========================================================
# INPUT AND OUTPUT PATHS
# ==========================================================

INPUT_FOLDER = "dataset/train/genuine/aadhaar"
OUTPUT_FOLDER = "dataset/augmented/genuine/aadhaar"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ==========================================================
# NUMBER OF AUGMENTATIONS PER IMAGE
# ==========================================================

NUM_AUGMENTATIONS = 20

# ==========================================================
# AUGMENTATION PIPELINE
# Compatible with Albumentations 2.0.8
# ==========================================================

transform = A.Compose([

    A.Rotate(
        limit=5,
        border_mode=cv2.BORDER_CONSTANT,
        p=0.8
    ),

    A.RandomBrightnessContrast(
        brightness_limit=0.20,
        contrast_limit=0.20,
        p=0.8
    ),

    A.GaussianBlur(
        blur_limit=(3,5),
        p=0.4
    ),

    A.GaussNoise(
        std_range=(0.02,0.08),
        p=0.4
    ),

    A.Perspective(
        scale=(0.02,0.05),
        p=0.4
    ),

    A.ImageCompression(
        quality_range=(40,80),
        p=0.5
    )

])

# ==========================================================
# LOAD IMAGES
# ==========================================================

image_files = [

    f for f in os.listdir(INPUT_FOLDER)

    if f.lower().endswith((".png",".jpg",".jpeg"))

]

print("\n===================================")
print("      DATA AUGMENTATION STARTED")
print("===================================\n")

generated_images = 0
failed_images = 0

# ==========================================================
# PROCESS
# ==========================================================

for image_name in tqdm(image_files):

    image_path = os.path.join(INPUT_FOLDER, image_name)

    image = cv2.imread(image_path)

    if image is None:
        print(f"Could not read : {image_name}")
        failed_images += 1
        continue

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    filename = os.path.splitext(image_name)[0]

    # Save Original

    original_save = os.path.join(
        OUTPUT_FOLDER,
        f"{filename}_original.png"
    )

    cv2.imwrite(
        original_save,
        cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    )

    generated_images += 1

    # Generate Augmented Images

    for i in range(NUM_AUGMENTATIONS):

        augmented = transform(image=image)

        aug_img = augmented["image"]

        aug_img = cv2.cvtColor(
            aug_img,
            cv2.COLOR_RGB2BGR
        )

        save_path = os.path.join(

            OUTPUT_FOLDER,

            f"{filename}_aug_{i+1}.png"

        )

        cv2.imwrite(save_path, aug_img)

        generated_images += 1

# ==========================================================
# REPORT
# ==========================================================

print("\n===================================")
print("      AUGMENTATION COMPLETED")
print("===================================\n")

print(f"Original Images      : {len(image_files)}")
print(f"Generated Images     : {generated_images}")
print(f"Failed Images        : {failed_images}")

print("\nSaved Folder :")
print(OUTPUT_FOLDER)

print("\nDataset Ready for Deep Learning!")