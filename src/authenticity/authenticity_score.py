def calculate_authenticity_score(
        aadhaar_found,
        face_found,
        gov_logo,
        aadhaar_logo,
        digilocker_logo,
        layout_valid,
        ela_score):

    score = 0

    # Aadhaar detected
    if aadhaar_found:
        score += 15

    # Face present
    if face_found:
        score += 15

    # Government logo
    if gov_logo:
        score += 15

    # Aadhaar logo
    if aadhaar_logo:
        score += 15

    # DigiLocker logo
    if digilocker_logo:
        score += 10

    # Layout verification
    if layout_valid:
        score += 20

    # Tampering score
    if ela_score < 40:
        score += 10

    return score


def authenticity_verdict(score):

    if score >= 80:
        return "HIGHLY GENUINE"

    elif score >= 60:
        return "PROBABLY GENUINE"

    elif score >= 40:
        return "SUSPICIOUS"

    else:
        return "HIGH RISK FAKE"