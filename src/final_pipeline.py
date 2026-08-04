from ocr.easyocr_test import extract_text
from verification.face_detection import detect_face
from tampering.ela_detection import calculate_ela
from fraud_detection.fraud_score import *

def analyze_document(image_path):

    # OCR
    text = extract_text(image_path)

    # Document detection
    document_type = "UNKNOWN"

    if "aadhaar" in text.lower():
        document_type = "AADHAAR"

    elif "income tax" in text.lower() or "permanent account number" in text.lower():
        document_type = "PAN"

    # Aadhaar verification
    aadhaar_found = "aadhaar" in text.lower()

    # DOB detection
    import re

    dob_patterns = [
        r"\d{2}/\d{2}/\d{4}",
        r"\d{2}-\d{2}-\d{4}",
        r"\d{4}-\d{2}-\d{2}"
    ]

    dob_found = False

    for pattern in dob_patterns:
        if re.search(pattern, text):
            dob_found = True
            break

    # Gender detection
    gender_found = (
        "male" in text.lower()
        or
        "female" in text.lower()
    )

    # Face detection
    face_found = detect_face(image_path)

    # ELA
    ela_score = calculate_ela(image_path)

    # Fraud score
    score = calculate_aadhaar_score(
        aadhaar_found,
        dob_found,
        gender_found,
        face_found,
        ela_score
    )

    return {
        "document_type": document_type,
        "aadhaar_found": aadhaar_found,
        "dob_found": dob_found,
        "gender_found": gender_found,
        "face_found": face_found,
        "ela_score": ela_score,
        "fraud_score": score,
        "verdict": verdict(score)
    }


if __name__ == "__main__":

    result = analyze_document(
        r"dataset\genuine\sample.png"
    )

    print("\n========== DOCUMENT FRAUD ANALYSIS ==========\n")

    for k, v in result.items():
        print(k, ":", v)