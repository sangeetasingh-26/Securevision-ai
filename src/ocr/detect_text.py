import os
from paddleocr import PaddleOCR

# ==========================================================
# OCR INITIALIZATION
# ==========================================================

ocr = PaddleOCR(
    use_textline_orientation=True,
    lang="en"
)

# ==========================================================
# IMAGE PATH
# ==========================================================

IMAGE_FOLDER = "dataset/genuine/aadhaar"
IMAGE_NAME = "aadhaar_001.png"

image_path = os.path.join(
    IMAGE_FOLDER,
    IMAGE_NAME
)

# ==========================================================
# CHECK IMAGE EXISTS
# ==========================================================

if not os.path.exists(image_path):
    print("=" * 60)
    print("ERROR : Image not found!")
    print("Expected Path :", image_path)
    print("=" * 60)
    exit()

print("=" * 60)
print("OCR DETECTION")
print("=" * 60)
print("Using Image :", image_path)

# ==========================================================
# RUN OCR
# ==========================================================

results = ocr.predict(image_path)

# ==========================================================
# PRINT RESULTS
# ==========================================================

print("\nOCR OUTPUT")
print("=" * 60)

for page in results:

    if "rec_texts" in page:

        texts = page["rec_texts"]
        scores = page["rec_scores"]
        boxes = page["rec_boxes"]

        for text, score, box in zip(texts, scores, boxes):

            print(f"Text       : {text}")
            print(f"Confidence : {score:.4f}")
            print(f"Box        : {box}")
            print("-" * 50)

print("\nOCR Completed Successfully!")