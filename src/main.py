from fraud_detection.fraud_score import *

# Example values from your previous tests

aadhaar_found = False
pan_found = True
dob_found = True
gender_found = True
ela_score = 87

# Calculate fraud score
score = calculate_fraud_score(
    aadhaar_found,
    pan_found,
    dob_found,
    gender_found,
    ela_score
)

# Display results
print("\n===== FRAUD ANALYSIS =====")
print("Aadhaar Found :", aadhaar_found)
print("PAN Found     :", pan_found)
print("DOB Found     :", dob_found)
print("Gender Found  :", gender_found)
print("ELA Score     :", ela_score)

print("\nFraud Score :", score)
print("Verdict     :", verdict(score))