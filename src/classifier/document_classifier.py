import easyocr

reader = easyocr.Reader(['en'])

result = reader.readtext(r"dataset\genuine\sample.png")

text = " ".join([item[1] for item in result]).lower()

print("\n===== EXTRACTED TEXT =====")
print(text)

print("\n===== DOCUMENT TYPE =====")

# Aadhaar Detection
if ("aadhaar" in text or
    "government of india" in text or
    "unique identification authority" in text):
    
    print("AADHAAR CARD DETECTED")

# PAN Detection
elif ("income tax department" in text or
      "permanent account number" in text or
      "permanent account no" in text):
    
    print("PAN CARD DETECTED")

else:
    print("UNKNOWN DOCUMENT")