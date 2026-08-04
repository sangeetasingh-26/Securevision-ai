import os
import shutil
import random

random.seed(42)

# ----------------------------
# SOURCE FOLDERS
# ----------------------------

GENUINE_DIR = "dataset/genuine/aadhaar"
FAKE_DIR = "dataset/generated_fake_v3"

# ----------------------------
# DESTINATION
# ----------------------------

OUTPUT_DIR = "dataset/finetune"

TRAIN_RATIO = 0.8

# ----------------------------
# CREATE FOLDERS
# ----------------------------

folders = [
    "train/Genuine",
    "train/Fake",
    "validation/Genuine",
    "validation/Fake"
]

for folder in folders:
    os.makedirs(os.path.join(OUTPUT_DIR, folder), exist_ok=True)

# ----------------------------
# SPLIT FUNCTION
# ----------------------------

def split_and_copy(src_folder, train_folder, val_folder):

    images = [
        f for f in os.listdir(src_folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    random.shuffle(images)

    split = int(len(images) * TRAIN_RATIO)

    train_images = images[:split]
    val_images = images[split:]

    for img in train_images:
        shutil.copy(
            os.path.join(src_folder, img),
            os.path.join(train_folder, img)
        )

    for img in val_images:
        shutil.copy(
            os.path.join(src_folder, img),
            os.path.join(val_folder, img)
        )

    return len(train_images), len(val_images)

# ----------------------------
# COPY GENUINE
# ----------------------------

g_train, g_val = split_and_copy(
    GENUINE_DIR,
    os.path.join(OUTPUT_DIR, "train/Genuine"),
    os.path.join(OUTPUT_DIR, "validation/Genuine")
)

# ----------------------------
# COPY FAKE
# ----------------------------

f_train, f_val = split_and_copy(
    FAKE_DIR,
    os.path.join(OUTPUT_DIR, "train/Fake"),
    os.path.join(OUTPUT_DIR, "validation/Fake")
)

print("="*50)
print("Fine-tuning Dataset Created")
print("="*50)

print(f"Genuine Train : {g_train}")
print(f"Genuine Val   : {g_val}")

print(f"Fake Train    : {f_train}")
print(f"Fake Val      : {f_val}")