from PIL import Image
from PIL.ExifTags import TAGS
import os

image_path = r"dataset\genuine\sample.png"

print("\n===== METADATA ANALYSIS =====\n")

# Basic file information
file_size = os.path.getsize(image_path)
print("File Size:", file_size, "bytes")

img = Image.open(image_path)

print("Format:", img.format)
print("Dimensions:", img.size)
print("Color Mode:", img.mode)

# EXIF Metadata
exif = img.getexif()

if exif:
    print("\nEXIF DATA:\n")

    for tag_id, value in exif.items():
        tag = TAGS.get(tag_id, tag_id)
        print(f"{tag}: {value}")
else:
    print("\nNo EXIF metadata found.")