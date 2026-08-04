import os
import cv2
import random

from occlusion import apply as occlusion
from blur_region import apply as blur
from compression import apply as compression

INPUT = "dataset/test/genuine/aadhaar"
OUTPUT = "dataset/test/fake/aadhaar"


os.makedirs(OUTPUT, exist_ok=True)

images = [

    f for f in os.listdir(INPUT)

    if f.lower().endswith((".png",".jpg",".jpeg"))

]

print("\n===== GENERATING FAKE DATASET =====\n")

count = 0

for img_name in images:

    img_path = os.path.join(INPUT,img_name)

    image = cv2.imread(img_path)

    if image is None:
        continue

    fake = image.copy()

    # Randomly choose 2 or 3 forgery operations
    operations = random.sample(
        [occlusion, blur, compression],
        random.randint(2,3)
    )

    for op in operations:
        fake = op(fake)

    save_name = "fake_" + img_name

    cv2.imwrite(
        os.path.join(OUTPUT,save_name),
        fake
    )

    count += 1

print("Generated Fake Images :",count)
print("Saved at :",OUTPUT)