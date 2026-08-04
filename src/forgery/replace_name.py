from PIL import ImageDraw, ImageFont


def replace_text(image, box, new_text):
    """
    Replace text inside OCR bounding box with improved fitting.
    """

    draw = ImageDraw.Draw(image)

    # OCR coordinates
    x1 = int(box[0][0])
    y1 = int(box[0][1])

    x2 = int(box[2][0])
    y2 = int(box[2][1])

    box_width = x2 - x1
    box_height = y2 - y1

    # -----------------------------------------
    # Automatically choose font size
    # -----------------------------------------

    font_size = max(14, int(box_height * 0.75))

    while True:

        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except:
            font = ImageFont.load_default()
            break

        bbox = draw.textbbox((0, 0), new_text, font=font)

        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        if text_width <= box_width and text_height <= box_height:
            break

        font_size -= 1

        if font_size <= 10:
            break

    # -----------------------------------------
    # Center text inside OCR box
    # -----------------------------------------

    text_x = x1 + (box_width - text_width) // 2
    text_y = y1 + (box_height - text_height) // 2

    # -----------------------------------------
    # Erase only the text region
    # -----------------------------------------

    padding = 2

    draw.rectangle(
        (
            text_x - padding,
            text_y - padding,
            text_x + text_width + padding,
            text_y + text_height + padding
        ),
        fill="white"
    )

    # -----------------------------------------
    # Draw new text
    # -----------------------------------------

    draw.text(
        (text_x, text_y),
        new_text,
        fill=(40, 40, 40),
        font=font
    )

    return image