import easyocr

reader = easyocr.Reader(['en'])

def extract_text(image_path):

    result = reader.readtext(image_path)

    text = " ".join([item[1] for item in result])

    return text


if __name__ == "__main__":

    text = extract_text(r"dataset\genuine\sample.png")

    print("\n===== EXTRACTED TEXT =====\n")
    print(text)