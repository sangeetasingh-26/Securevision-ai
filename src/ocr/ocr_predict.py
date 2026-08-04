import easyocr
import re

# Load OCR model once
reader = easyocr.Reader(['en', 'hi'], gpu=False)


def extract_information(image_path):

    
    results =  reader.readtext(
              image_path,
              detail=1,
              paragraph=False
       )
    
    
    print(results)
 


    texts = []

    for item in results:
        if item[2] > 0.15:
            texts.append(item[1])

    full_text = "\n".join(texts)
    

    print("\n========== OCR OUTPUT ==========\n")
   
   
    for item in results:
        print(item)
   
    print("\n===============================\n")

    info = {
        "name": "Not Found",
        "dob": "Not Found",
        "gender": "Not Found",
        "aadhaar": "Not Found",
        "raw_text": full_text,
        "boxes": results
    }





    # -------------------------
    # Aadhaar Number
    # -------------------------



    clean_text = re.sub(r"[^0-9]", "", full_text)

    aadhaar = re.search(r"\d{12}", clean_text)

    if aadhaar:

        number = aadhaar.group()

        info["aadhaar"] = (
            number[:4] + " " +
            number[4:8] + " " +
            number[8:]
      )



    # -------------------------
    # DOB
    # -------------------------
    
    
    hindi_digits = str.maketrans(
        "०१२३४५६७८९",
        "0123456789"
    )

    full_text = full_text.translate(hindi_digits)

    dob = re.search(
        r"(?:DOB|Date of Birth|Year of Birth)?\s*[:\-]?\s*(\d{2}/\d{2}/\d{4})",
        full_text,
        re.IGNORECASE
    )

    if dob:
        info["dob"] = dob.group(1)

    else:
        year = re.search(
            r"Year of Birth\s*:?\s*(\d{4})",
            full_text,
            re.IGNORECASE
        )

        if year:
            info["dob"] = year.group(1)
    

    # -------------------------
    # Gender
    # -------------------------
    text_lower = full_text.lower()

    # Female first (because female contains male)
    if "female" in text_lower or "महिला" in full_text:
        info["gender"] = "Female"

    elif "male" in text_lower or "पुरुष" in full_text:
        info["gender"] = "Male"

    # -------------------------
    # Name Detection
    # -------------------------

    skip_words = [
        "government",
        "india",
        "year",
        "birth",
        "aadhaar",
        "authority",
        "unique",
        "dob",
        "female",
        "male"
    ]

    for i, item in enumerate(results):

        text = item[1].strip()

        lower = text.lower()

        if any(word in lower for word in skip_words):
            continue

        if re.search(r"\d", text):
            continue

        if len(text.split()) < 2:
            continue

        if re.fullmatch(r"[A-Za-z ]+", text):

            info["name"] = text
            break

    # -------------------------
    # Name before DOB
    # -------------------------

    if info["name"] == "Not Found":

        for i in range(len(results)):

            txt = results[i][1].lower()

            if (
                "year of birth" in txt
                or "dob" in txt
                or "जन्म" in txt
            ):

                if i > 0:

                    candidate = results[i - 1][1].strip()

                    if (
                        len(candidate.split()) >= 2
                        and not re.search(r"\d", candidate)
                    ):

                        info["name"] = candidate
                        break

    print("FINAL NAME =", info["name"])
    print(full_text)
    return info