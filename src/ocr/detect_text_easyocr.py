import easyocr
import cv2

IMAGE_PATH = "dataset/genuine/aadhaar/aadhaar_001.png"

reader = easyocr.Reader(['en'])

results = reader.readtext(IMAGE_PATH)

print("=" * 60)
print("OCR RESULTS")
print("=" * 60)

for result in results:

    box = result[0]
    text = result[1]
    confidence = result[2]

    print("Text :", text)
    print("Confidence :", round(confidence,4))
    print("Box :", box)
    print("-"*50)