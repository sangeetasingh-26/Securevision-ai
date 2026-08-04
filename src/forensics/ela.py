from PIL import Image, ImageChops, ImageEnhance
import os

def perform_ela(image_path, quality=90):

    temp_path = "temp_ela.jpg"

    original = Image.open(image_path).convert("RGB")

    original.save(temp_path, "JPEG", quality=quality)

    compressed = Image.open(temp_path)

    ela_image = ImageChops.difference(original, compressed)

    extrema = ela_image.getextrema()

    max_diff = max([ex[1] for ex in extrema])

    if max_diff == 0:
        max_diff = 1

    scale = 255.0 / max_diff

    ela_image = ImageEnhance.Brightness(ela_image).enhance(scale)

    os.remove(temp_path)

    return ela_image
from PIL import ImageStat

def ela_score(ela_image):

    stat = ImageStat.Stat(ela_image)

    score = sum(stat.mean) / len(stat.mean)

    return score