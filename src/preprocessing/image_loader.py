import cv2

# Image path
image_path = r"dataset\genuine\sample.png"

# Read image
image = cv2.imread(image_path)

# Check if image exists
if image is None:
    print("❌ Image not found!")
    exit()

# Get image details
height, width, channels = image.shape

print("\n===== IMAGE INFORMATION =====\n")
print(f"Width    : {width}")
print(f"Height   : {height}")
print(f"Channels : {channels}")
print(f"Datatype : {image.dtype}")

print("\n✅ Image loaded successfully.")