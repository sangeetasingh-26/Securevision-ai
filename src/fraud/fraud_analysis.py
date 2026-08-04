import re
print("fraud_analysis.py is running")
def fraud_analysis(prediction, confidence, ocr_info):

    report = []

    risk = "LOW"

    recommendation = "Document requires further verification."

    # ------------------------------
    # AI Prediction
    # ------------------------------

    if prediction == "Fake":

        risk = "HIGH"

        recommendation = "Manual verification required."

        report.append("Image Manipulation Detected")

    # ------------------------------
    # Aadhaar Number
    # ------------------------------

    if ocr_info["aadhaar"] == "Not Found":

        report.append("Aadhaar Number Missing")

    # ------------------------------
    # Name
    # ------------------------------

    if ocr_info["name"] == "Not Found":

        report.append("Name Missing")

    # ------------------------------
    # DOB
    # ------------------------------

    if ocr_info["dob"] == "Not Found":

        report.append("DOB Missing")

    # ------------------------------
    # Gender
    # ------------------------------

    if ocr_info["gender"] == "Not Found":

        report.append("Gender Missing")
    # ------------------------------
# Suspicious Name
# ------------------------------

    suspicious = [
      "xxxx",
      "test",
      "dummy",
      "sample",
      "aaaa",
      "hrd",
      "tarr"
    ]

    if ocr_info["name"] != "Not Found":

      for word in suspicious:

        if word in ocr_info["name"].lower():

            report.append("Suspicious Name")
            break
    # ------------------------------
# Aadhaar Format
# ------------------------------



    if not re.fullmatch(r"\d{4}\s\d{4}\s\d{4}", ocr_info["aadhaar"]):

      report.append("Invalid Aadhaar Format")
    # ------------------------------
    # Confidence
    # ------------------------------

    if confidence < 0.70:
       report.append("Low Model Confidence")
    # ------------------------------
# Risk Calculation
# ------------------------------
    risk_score = len(report)

    if prediction == "Fake":
      risk = "HIGH"

    elif risk_score >= 4:
      risk = "HIGH"

    elif risk_score >= 2:
      risk = "MEDIUM"

    else:
      risk = "LOW"
    # ------------------------------
# Recommendation
# ------------------------------

    if risk == "HIGH":
      recommendation = "High risk of fraud detected. Manual verification required."

    elif risk == "MEDIUM":
      recommendation = "Document appears suspicious. Please verify manually."

    else:
      recommendation = "Document appears genuine."
    return {

    "risk": risk,

    "recommendation": recommendation,

    "report": report
}