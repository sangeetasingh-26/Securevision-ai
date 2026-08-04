import easyocr
import re

# Initialize OCR
reader = easyocr.Reader(['en'])

# Read image
result = reader.readtext(r"dataset\genuine\sample.png")

# Merge text
text = " ".join([item[1] for item in result])

print("\n===== EXTRACTED DATA =====\n")
print(text)

print("\n===== RAW TEXT =====\n")
print(repr(text))

print("\n===== AADHAAR VERIFICATION =====\n")

# Aadhaar Detection
if "aadhaar" in text.lower():
    print("✓ Aadhaar Document Detected")
else:
    print("✗ Aadhaar Document Missing")

# Aadhaar Number Detection
aadhaar_patterns = [
    r"\d{4}\s\d{4}\s\d{4}",
    r"\d{12}",
    r"X{8}\d{4}",
    r"x{8}\d{4}"
]

aadhaar_found = False

for pattern in aadhaar_patterns:
    match = re.findall(pattern, text)
    if match:
        print("✓ Aadhaar Number :", match[0])
        aadhaar_found = True
        break

if not aadhaar_found:
    print("✗ Aadhaar Number Missing")

# DOB Detection
dob_patterns = [
    r"\d{2}/\d{2}/\d{4}",
    r"\d{2}-\d{2}-\d{4}",
    r"\d{4}-\d{2}-\d{2}"
]

dob_found = False

for pattern in dob_patterns:
    match = re.findall(pattern, text)
    if match:
        print("✓ DOB :", match[0])
        dob_found = True
        break

if not dob_found:
    print("✗ DOB Missing")

# Gender Detection
if "male" in text.lower():
    print("✓ Gender : Male")

elif "female" in text.lower():
    print("✓ Gender : Female")

else:
    print("✗ Gender Missing")