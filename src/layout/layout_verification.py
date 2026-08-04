def verify_layout(ocr_info):

    report = []

    boxes = ocr_info["boxes"]

    if len(boxes) == 0:
        report.append("❌ No OCR text detected.")
        return report

    report.append("OCR text detected successfully.")

    # -------------------------------
    # Government Position
    # -------------------------------

    found = False

    for item in boxes:

        bbox = item[0]
        text = item[1].lower()

        if "government" in text or "india" in text:

            found = True

            y = bbox[0][1]

            if y < 150:
                report.append("✅ Government text is in correct position.")
            else:
                report.append("❌ Government text is not in expected position.")

            break

    if not found:
        report.append("❌ Government text not detected.")

    # -------------------------------
    # Name Position
    # -------------------------------

    report.append(f"Detected Name: {ocr_info['name']}")

    if ocr_info["name"] != "Not Found":

        name = ocr_info["name"].lower()

        for item in boxes:

            bbox = item[0]
            text = item[1].lower()

            if name in text:

                y = bbox[0][1]

                if 120 < y < 450:
                    report.append("✅ Name is in expected position.")
                else:
                    report.append("❌ Name is not in expected position.")

                break

    else:
        report.append("❌ Name not detected by OCR")

    # -------------------------------
    # DOB Position
    # -------------------------------

    if ocr_info["dob"] != "Not Found":

        dob = ocr_info["dob"]

        for item in boxes:

            bbox = item[0]
            text = item[1]

            if dob in text:

                y = bbox[0][1]

                if 250 < y < 550:
                    report.append("✅ DOB is in expected position.")
                else:
                    report.append("❌ DOB is not in expected position.")

                break
    # -------------------------------
# Gender Position
# -------------------------------

    if ocr_info["gender"] != "Not Found":

      gender = ocr_info["gender"].lower()

      for item in boxes:

        bbox = item[0]
        text = item[1].lower()

        if gender in text:

            y = bbox[0][1]

            if 300 < y < 650:
                report.append("✅ Gender is in expected position.")
            else:
                report.append("❌ Gender is not in expected position.")

            break
    else:
      report.append("❌ Gender not detected by OCR")
    # -------------------------------
# Aadhaar Position
# -------------------------------

    if ocr_info["aadhaar"] != "Not Found":

      aadhaar = ocr_info["aadhaar"]

      for item in boxes:

        bbox = item[0]
        text = item[1]

        if aadhaar[-4:] in text:

            y = bbox[0][1]

            if y > 380:
                report.append("✅ Aadhaar Number is in expected position.")
            else:
                report.append("❌ Aadhaar Number is not in expected position.")

            break
    return report