from PIL import Image, ImageChops, ImageEnhance
import os

def calculate_ela(image_path):

    original = Image.open(image_path).convert("RGB")

    original.save("temp.jpg", "JPEG", quality=90)

    compressed = Image.open("temp.jpg")

    ela_image = ImageChops.difference(
        original,
        compressed
    )

    extrema = ela_image.getextrema()

    max_diff = max(
        [channel[1] for channel in extrema]
    )

    if max_diff == 0:
        max_diff = 1

    scale = 255.0 / max_diff

    ela_image = ImageEnhance.Brightness(
        ela_image
    ).enhance(scale)

    ela_image.save("ela_output.png")

    os.remove("temp.jpg")

    return max_diff


if __name__ == "__main__":

    score = calculate_ela(
        r"dataset\genuine\sample.png"
    )

    print(score)