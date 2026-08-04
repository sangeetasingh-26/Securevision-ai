import easyocr
import re

# Initialize EasyOCR
reader = easyocr.Reader(['en'])

# Path of PAN image
image_path = "dataset/genuine/pan_sample.png"

# Extract text
result = reader.readtext(image_path)

# Convert OCR output to one string
text = " ".join([item[1] for item in result])

print("\n===== EXTRACTED DATA =====")
print(text)

print("\n===== PAN VERIFICATION =====")

# PAN Number
pan_pattern = r'[A-Z]{5}[0-9O]{4}[A-Z]'
pan = re.search(pan_pattern, text.upper())

if pan:
    pan_number = pan.group().replace('O', '0')
    print("✓ PAN Number:", pan_number)
else:
    print("✗ PAN Number Missing")

# PAN Card Detection
keywords = [
    "PAN CARD",
    "INCOME TAX",
    "GOVT",
    "DIGILOCKER"
]

if any(word in text.upper() for word in keywords):
    print("✓ PAN Card Detected")
else:
    print("✗ PAN Card Not Detected")

# DOB Detection
dob_pattern = r'\d{2}[-/]\d{2}[-/]\d{4}'
dob = re.search(dob_pattern, text)

if dob:
    print("✓ DOB:", dob.group())
else:
    print("✗ DOB Missing")