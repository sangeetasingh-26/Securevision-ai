import cv2

# Reference genuine Aadhaar
template_path = r"reference_templates\aadhaar_front.png"

# Document to verify
test_path = r"dataset\genuine\sample.png"

# Read images
template = cv2.imread(template_path, 0)
test = cv2.imread(test_path, 0)

if template is None:
    print("❌ Template image not found")
    exit()

if test is None:
    print("❌ Test image not found")
    exit()

# Create ORB detector
orb = cv2.ORB_create(1500)

# Extract features
kp1, des1 = orb.detectAndCompute(template, None)
kp2, des2 = orb.detectAndCompute(test, None)

if des1 is None or des2 is None:
    print("❌ Feature extraction failed")
    exit()

# Match features
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

matches = bf.match(des1, des2)

# Sort matches
matches = sorted(matches, key=lambda x: x.distance)

# Similarity score
similarity = (
    len(matches) /
    max(len(kp1), len(kp2))
) * 100

print("\n===== TEMPLATE AUTHENTICITY =====\n")
print("Template Keypoints :", len(kp1))
print("Document Keypoints :", len(kp2))
print("Matched Features   :", len(matches))
print(f"Similarity Score   : {similarity:.2f}%")

if similarity > 50:
    print("\n✓ DOCUMENT STRUCTURE LOOKS GENUINE")
else:
    print("\n✗ TEMPLATE MISMATCH DETECTED")