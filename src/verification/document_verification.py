import re

def verify_document(ocr_info):

    report = []
    score = 100

    name = ocr_info["name"]
    dob = ocr_info["dob"]
    gender = ocr_info["gender"]
    aadhaar = ocr_info["aadhaar"]

    # -----------------------
    # Name Validation
    # -----------------------

    if name == "Not Found":

        report.append("❌ Name missing")
        score -= 25

    else:

        report.append("✅ Name detected")

        # Too short name
        if len(name) < 5:
            report.append("❌ Name too short")
            score -= 15

        # Invalid characters
        if not re.fullmatch(r"[A-Za-z ]+", name):
            report.append("❌ Invalid characters in Name")
            score -= 20

        # Suspicious OCR words
        suspicious = [
            "xxxx",
            "test",
            "dummy",
            "sample",
            "aaaa",
            "hrd",
            "tarr"
        ]

        for word in suspicious:

            if word in name.lower():

                report.append("❌ Suspicious Name Detected")
                score -= 25
                break

    # -----------------------
    # Aadhaar Validation
    # -----------------------

    if re.fullmatch(r"\d{4}\s\d{4}\s\d{4}", aadhaar):

        report.append("✅ Aadhaar format valid")

    else:

        report.append("❌ Aadhaar format invalid")
        score -= 30

    # -----------------------
    # DOB Validation
    # -----------------------

    if dob != "Not Found":

        report.append("✅ DOB detected")

    else:

        report.append("❌ DOB missing")
        score -= 20

    # -----------------------
    # Gender Validation
    # -----------------------

    if gender in ["Male", "Female"]:

        report.append("✅ Gender detected")

    else:

        report.append("❌ Gender missing")
        score -= 15
    raw = ocr_info["raw_text"].lower()

    required_keywords = [
     "government of india",
     "aadhaar"
    ]

    missing = 0

    for word in required_keywords:
      if word in raw:
        report.append(f"✅ {word} detected")
      else:
        report.append(f"❌ {word} missing")
        missing += 1

    score -= missing * 20
    # -----------------------
    # Score Safety
    # -----------------------

    if score < 0:
        score = 0

    # -----------------------
    # Risk Level
    # -----------------------

    if score >= 90:

        risk = "Very Low"

    elif score >= 70:

        risk = "Low"

    elif score >= 50:

        risk = "Medium"

    else:

        risk = "High"

    return {

        "score": score,

        "risk": risk,

        "report": report

    }