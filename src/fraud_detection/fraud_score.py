def calculate_aadhaar_score(
        aadhaar_found=False,
        dob_found=False,
        gender_found=False,
        face_found=False,
        ela_score=0):

    fraud_score = 0

    if not aadhaar_found:
        fraud_score += 40

    if not dob_found:
        fraud_score += 20

    if not gender_found:
        fraud_score += 10

    if not face_found:
        fraud_score += 20

    if ela_score > 80:
        fraud_score += 20
    elif ela_score > 50:
        fraud_score += 10

    return min(fraud_score, 100)


def verdict(score):

    if score <= 20:
        return "GENUINE"

    elif score <= 50:
        return "SUSPICIOUS"

    else:
        return "FAKE"