from paddleocr import PaddleOCR
import cv2

# Initialize OCR
ocr = PaddleOCR(lang='en')

# Read image using OpenCV
img = cv2.imread(r"dataset\genuine\sample.png")

# Run OCR
result = ocr.predict(img)

# Print result
print(result)
