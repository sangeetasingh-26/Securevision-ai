import cv2

image_path = r"dataset\genuine\sample.png"

img = cv2.imread(image_path)

if img is None:
    print("Image not found")
    exit()

height, width, _ = img.shape

print("\n===== LOGO VERIFICATION =====\n")

# Government emblem region
gov_region = img[
    int(height*0.02):int(height*0.20),
    int(width*0.00):int(width*0.10)
]

# Aadhaar logo region
aadhaar_region = img[
    int(height*0.00):int(height*0.20),
    int(width*0.75):int(width*0.98)
]

# DigiLocker region
digilocker_region = img[
    int(height*0.15):int(height*0.40),
    int(width*0.65):int(width*0.95)
]

print("Government Logo Shape :", gov_region.shape)
print("Aadhaar Logo Shape    :", aadhaar_region.shape)
print("DigiLocker Shape      :", digilocker_region.shape)

cv2.imwrite("government_logo.png", gov_region)
cv2.imwrite("aadhaar_logo.png", aadhaar_region)
cv2.imwrite("digilocker_logo.png", digilocker_region)

print("\n✓ Logos extracted successfully")