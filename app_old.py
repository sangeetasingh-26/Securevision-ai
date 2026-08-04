
import os   

import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from src.models.model import build_model
from src.models.config import DEVICE, BEST_MODEL
from src.ocr.ocr_predict import extract_information 
from src.fraud.fraud_analysis import fraud_analysis
from src.layout.layout_verification import verify_layout
from src.forensics.ela import perform_ela, ela_score
from src.verification.document_verification import verify_document


# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="AI Document Fraud Detection",
    page_icon="🛡️",
    layout="wide"
)
st.markdown("""
<div style="text-align:center;padding:30px">

<h1 style="font-size:48px;">
🛡 AI Document Fraud Detection
</h1>

<h3 style="color:#9ecfff;">
Detect Fake Aadhaar Cards using Deep Learning,
OCR, Error Level Analysis & Computer Vision
</h3>

<br>

<p style="font-size:18px;color:#cbd5e1;">

Upload an Aadhaar document and let AI verify its
authenticity within seconds.

</p>

</div>
""",unsafe_allow_html=True)
# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    model = build_model()

    model.load_state_dict(
        torch.load(
          BEST_MODEL,
          map_location=DEVICE
        )
    )

    model.to(DEVICE)
    model.eval()

    return model

model = load_model()
# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🛡 Project Details")

    st.markdown("---")

    st.write("### Model")
    st.success("EfficientNet-B0")

    st.write("### Accuracy")
    st.success("97.73%")

    st.write("### Dataset")

    st.write("✅ Genuine : 2,976")

    st.write("❌ Fake : 4,650")

    st.markdown("---")

    st.write("### Developer")

    st.write("**Bhuvi Jain**")

    st.write("**Sangeeta Singh**")

    st.write("**Shakshi Bajaj**")

    st.write("**Vanshika Parashar**")

    st.markdown("---")

    st.info("AI Powered Intelligent Document Fraud Detection")
# ==========================================
# IMAGE TRANSFORM
# ==========================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

classes = ["Genuine", "Fake"]

# ==========================================
# FILE UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload Image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    import tempfile

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".png")

    image.save(temp_file.name)

    ocr_info = extract_information(temp_file.name)
    layout_report = verify_layout(ocr_info)
    verification = verify_document(ocr_info)
    

# ==========================================
# Aadhaar Validation
# ==========================================

# ==========================================
# Aadhaar Field Validation
# ==========================================

    missing_fields = []

    if ocr_info["name"] == "Not Found":
      missing_fields.append("Name")

    if ocr_info["dob"] == "Not Found":
      missing_fields.append("DOB")

    if ocr_info["gender"] == "Not Found":
      missing_fields.append("Gender")

    if ocr_info["aadhaar"] == "Not Found":
      missing_fields.append("Aadhaar Number")

    if len(missing_fields) >= 2:
      st.warning("⚠ Suspicious Aadhaar Card Detected")

      st.write("Missing Fields:")

      for field in missing_fields:
        st.write(f"• {field}")

    temp_file.close()

    col1, col2 = st.columns([1.2, 1])

    with col1:

        st.image(
            image,
            caption="Uploaded Aadhaar Card",
            width="stretch"
        )

    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        output = model(input_tensor)

        probabilities = torch.softmax(output, dim=1)

        confidence, prediction = torch.max(probabilities, 1)
        analysis = fraud_analysis(

            classes[prediction.item()],

            confidence.item(),

            ocr_info
        )

    with col2:

        st.success("Prediction Completed")

        if len(missing_fields) >= 3 or prediction.item() == 1:

          st.error("🧠 CNN Prediction : Fake")

        else:

          st.success("🧠 CNN Prediction : Genuine")

        st.metric(
            "Confidence",
            f"{confidence.item()*100:.2f}%"
        )
        st.markdown("---")

        st.subheader("📄 Extracted Information")

        st.write("**Name:**", ocr_info["name"])

        st.write("**DOB:**", ocr_info["dob"])

        st.write("**Gender:**", ocr_info["gender"])

        st.write("**Aadhaar:**", ocr_info["aadhaar"])
        st.markdown("---")
        st.subheader("📐 Layout Verification")

        for item in layout_report:
          st.write("✔", item)
        # ==========================================
# ERROR LEVEL ANALYSIS
# ==========================================

        st.markdown("---")
        st.subheader("🕵️ Error Level Analysis (ELA)")

        ela_image = perform_ela(temp_file.name)
        score = ela_score(ela_image)

        st.metric(
         "ELA Score",
         f"{score:.2f}"
        )

        st.image(
          ela_image,
          caption="ELA Output",
          use_container_width=True
       )
        # ==========================================
# FRAUD ANALYSIS
# ==========================================

        st.markdown("---")
        

        st.subheader("📋 Document Verification")

        for item in verification["report"]:
          st.write("✔", item)

        st.metric(
           "Verification Score",
           f'{verification["score"]}%'
       )

        st.metric(
           "Risk Level",
            verification["risk"]
        )

        st.subheader("🛡 Fraud Analysis")

        for item in analysis["report"]:
          st.write("✔", item)

        st.metric(
          "Risk Level",
           analysis["risk"]
       )

        # FINAL VERDICT

        # ==========================================
# FINAL DECISION
# ==========================================

    st.markdown("---")
    st.subheader("🎯 Final Decision")

    if prediction.item() == 1:

      st.error("🔴 INVALID / FAKE AADHAAR")

    elif verification["score"] < 40:

      st.error("🔴 INVALID / FAKE AADHAAR")

    elif verification["score"] < 70 and score > 15:

      st.warning("🟡 SUSPICIOUS AADHAAR")

    else:

        st.success("🟢 VALID AADHAAR")
    st.write("### Reason")

    if prediction.item() == 1:
      st.write("• AI model classified the document as Fake.")

    if verification["score"] < 40:
      st.write("• Verification score is extremely low.")

    if verification["score"] < 70 and verification["score"] >= 40:
      st.write("• Verification score indicates suspicious document.")

    if score > 25:
      st.write("• High ELA score detected. Manual verification recommended.")

    for item in analysis["report"]:
        st.write(f"• {item}")
        
        

        

# ==========================================
# CLASS PROBABILITIES
# ==========================================

        st.markdown("---")

        st.subheader("Class Probabilities")

        st.progress(float(probabilities[0][0]))

        st.write(
           f"🟢 Genuine : {probabilities[0][0].item()*100:.2f}%"
        )

        st.progress(float(probabilities[0][1]))

        st.write(
           f"🔴 Fake : {probabilities[0][1].item()*100:.2f}%"
        )
        # Delete temporary image
        if os.path.exists(temp_file.name):
             temp_file.close()
             os.remove(temp_file.name)
st.markdown("---")

st.caption(
    "AI Powered Intelligent Document Fraud Detection | B.Tech Major Project | 2026"
)   