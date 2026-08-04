def final_decision(cnn_prediction, ela_score, verification_score):

    score = 0

    # -----------------------
    # CNN
    # -----------------------

    if cnn_prediction == "Genuine":
        score += 40

    # -----------------------
    # ELA
    # -----------------------

    if ela_score < 10:
        score += 30

    elif ela_score < 20:
        score += 20

    else:
        score += 5

    # -----------------------
    # OCR Verification
    # -----------------------

    score += verification_score * 0.3

    # -----------------------

    if score >= 80:

        decision = "🟢 Genuine Document"

    elif score >= 60:

        decision = "🟡 Suspicious Document"

    else:

        decision = "🔴 Fake Document"

    return score, decision