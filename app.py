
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
<style>

/* Hide Streamlit Header */
header {visibility:hidden;}
footer {visibility:hidden;}
#MainMenu {visibility:hidden;}

.stApp{
    background:
        radial-gradient(circle at top left,#1e3a8a,#071A2F 40%),
        radial-gradient(circle at bottom right,#0F172A,#102A43 80%);
    color:white;
}

.block-container{
    padding-top:1rem;
}

[data-testid="stSidebar"]{
    background:#0B1F33;
    border-right:1px solid rgba(255,255,255,.1);
}

div[data-testid="stMetric"]{
    background:#102A43;
    border-radius:18px;
    padding:15px;
    border:1px solid rgba(255,255,255,.08);
    box-shadow:0px 10px 25px rgba(0,0,0,.25);
}

.stButton>button{
    width:100%;
    border-radius:12px;
    height:55px;
    font-size:18px;
    background:#00D4FF;
    color:black;
    font-weight:bold;
}

.stFileUploader{
    background:#102A43;
    border-radius:18px;
    padding:20px;
    border:2px dashed #00D4FF;
}

h1,h2,h3{
    color:white;
}

.result-card{

background:linear-gradient(135deg,#102A43,#1E3A5F);

padding:30px;

border-radius:25px;

border:1px solid rgba(255,255,255,.1);

box-shadow:0px 15px 35px rgba(0,0,0,.35);

text-align:center;

margin-bottom:20px;

transition:0.3s;

}

.result-card:hover{

transform:translateY(-5px);

box-shadow:0px 20px 45px rgba(0,212,255,.25);

}

</style>
""", unsafe_allow_html=True)
  #HERO

st.markdown("""
<div style="text-align:center;padding:40px">

<h1 style="
font-size:70px;
font-weight:800;
color:white;
letter-spacing:2px;
">
🛡 SecureVision AI
</h1>

<h3 style="color:#00D4FF;">
AI Powered Aadhaar Fraud Detection System
</h3>

<p style="font-size:20px;color:#d6e4f0;">

Deep Learning • OCR • Layout Verification • Error Level Analysis

</p>

</div>
""", unsafe_allow_html=True)

st.caption(
    "Upload an Aadhaar card to detect forgery using Deep Learning, OCR and Computer Vision."
)

st.markdown("""
<div style="text-align:center;margin-top:-10px;margin-bottom:25px;">

<span style="
background:#00D4FF;
padding:8px 25px;
border-radius:30px;
font-size:16px;
font-weight:bold;
color:black;
">

🚀 AI Powered • OCR • Deep Learning • ELA

</span>

</div>
""", unsafe_allow_html=True)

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

st.divider()

col1,col2,col3,col4 = st.columns(4)

with col1:
    st.metric("🧠 AI Model","EfficientNet-B0")

with col2:
    st.metric("🎯 Accuracy","97.73%")

with col3:
    st.metric("🔍 OCR","EasyOCR")

with col4:
    st.metric("⚡ Speed","< 3 sec")

st.divider()
# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🛡 SecureVision AI")
    st.image(
 "https://img.icons8.com/fluency/240/artificial-intelligence.png",
 width=120
 )

    st.markdown("---")

    st.metric("🧠 Model", "EfficientNet-B0")
    st.metric("🎯 Accuracy", "97.73%")

    st.write("### Dataset")

    st.write("✅ Genuine : 2,976")

    st.write("❌ Fake : 4,650")

    st.markdown("---")

    st.write("## 👨‍💻 Development Team")

    st.markdown("""
    **Sangeeta Singh**

    **Shakshi Bajaj**

   **Vanshika Parashar**

     **Bhuvi Jain**
   """)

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
st.markdown("## 📤 Upload Aadhaar Document")

st.info("Upload an Aadhaar card in PNG, JPG or JPEG format.")

uploaded_file = st.file_uploader(
    "📤 Upload Aadhaar Card",
    type=["png","jpg","jpeg"],
    help="Supported formats: PNG, JPG, JPEG"
)

if uploaded_file is not None:

    with st.spinner("🤖 AI is analyzing your document..."):

        image = Image.open(uploaded_file).convert("RGB")

        import tempfile

        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".png")

        image.save(temp_file.name)

        ocr_info = extract_information(temp_file.name)

        layout_report = verify_layout(ocr_info)

        verification = verify_document(ocr_info)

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


    st.divider()

    left,right = st.columns([1.2,1])

    with left:

         st.image(
            image,
            caption="Uploaded Aadhaar",
            use_container_width=True
            )

    with right:

        st.markdown(f"""
 <div class="result-card">

 <h2 style="color:#00D4FF;">
 🧠 AI Prediction
 </h2>

 <h1 style="font-size:42px;">

 {"🟢 VALID DOCUMENT" if prediction.item()==0 else "🔴 FAKE DOCUMENT"}

 </h1>

 <h3 style="color:white;">

 Confidence

 <br>

 {confidence.item()*100:.2f}%

 </h3>

 <p style="color:#A5B4C3;font-size:17px;">
 🧠 Model : EfficientNet-B0
 </p>

 <p style="color:#A5B4C3;font-size:17px;">
 🔍 OCR : EasyOCR
 </p>

 <p style="color:#A5B4C3;font-size:17px;">
 📄 Verification : Completed
 </p>

 
 </div>
 """, unsafe_allow_html=True)

           
        st.markdown("### 📊 AI Analysis")
        c1, c2 = st.columns(2)

        with c1:

             st.metric(
                "Confidence",
                f"{confidence.item()*100:.2f}%"
             )
        
        
             st.progress(float(confidence.item()))

        with c2:
            st.metric(
                "Verification Score",
                f'{verification["score"]}%'
            )
            
            st.progress(verification["score"]/100)

        


        
        risk = verification["risk"].lower()
        
        if risk == "low":
            st.success("🟢 Low Risk of Fraud")

        elif risk == "medium":
            st.warning("🟡 Medium Risk of Fraud")

        else:
            st.error("🔴 High Risk of Fraud")

        
        st.markdown("---")

        st.subheader("🛡 Fraud Analysis")

        for item in analysis["report"]:

            st.success("✔ " + item)

        st.metric(
            "Risk Level",
            analysis["risk"]
    )
         

        st.markdown("### ⚙ System Status")

        a, b, c = st.columns(3)

        with a:
             st.success("🧠 AI Model Loaded")

        with b:
             st.success("🔍 OCR Completed")

        with c:
            st.success("📄 Verification Done")    


    
    
    
    
    st.divider()






    st.subheader("📄 Extracted Information")

    c1, c2 = st.columns(2)

    with c1:

        st.metric(
            "👤 Card Holder",
            ocr_info["name"]
       )

        st.metric(
            "🎂 Date of Birth",
            ocr_info["dob"]
       )

    with c2:

        st.metric(
            "⚧ Gender",
            ocr_info["gender"]
       )

        st.metric(
            "🆔 Aadhaar Number",
            ocr_info["aadhaar"]
       )





    st.markdown("---")





    if (
        ocr_info["name"] != "Not Found"
        and ocr_info["dob"] != "Not Found"
        and ocr_info["gender"] != "Not Found"
        and ocr_info["aadhaar"] != "Not Found"
     ):

        st.success("✅ All Important Aadhaar Fields Successfully Extracted")

    else:

        st.warning("⚠ Some Aadhaar Information Could Not Be Extracted")



    st.caption("OCR Engine : EasyOCR | Language : English + Hindi")






    st.divider()








    st.subheader("📐 Layout Verification")

    for item in layout_report:
        if "not" in item.lower() or "missing" in item.lower():
            st.error(f"❌ " + item)
        else:   
            st.success(f"✅ " + item)






    st.markdown("---")

    st.subheader("🕵️ Error Level Analysis (ELA)")

    ela_image = perform_ela(temp_file.name)  

    score = ela_score(ela_image)

    col1, col2 = st.columns(2)

    with col1:

       st.image(
            image,
            caption="Original Aadhaar",
            use_container_width=True
    )

    with col2:

       st.image(
            ela_image,
            caption="ELA Output",
            use_container_width=True
    )

    st.metric(
        "ELA Score",
        f"{score:.2f}"
    )

    if score < 10:
        st.success("🟢 No Significant Image Tampering Detected")

    elif score < 20:
        st.warning("🟡 Slight Image Manipulation Suspected")

    else:
        st.error("🔴 High Probability of Image Tampering")        

    st.markdown("---")

    st.subheader("🎯 Final AI Decision") 


    if (


        prediction.item() == 0
        and verification["score"] >= 70
        and score < 15
        and ocr_info["aadhaar"] != "Not Found"
    ):


        st.success("🟢 VALID AADHAAR DOCUMENT")
        st.balloons()


        
    elif verification["score"] >= 40:

        st.warning("🟡 SUSPICIOUS DOCUMENT")

    else:

        st.error("🔴 FAKE DOCUMENT")


    st.markdown("### 📋 Decision Reason")

    st.write(f"✔ CNN Prediction : {'Genuine' if prediction.item()==0 else 'Fake'}")

    st.write(f"✔ Verification Score : {verification['score']}%")

    st.write(f"✔ ELA Score : {score:.2f}")

    st.write(f"✔ Risk Level : {verification['risk']}")    
    
    
    st.markdown("---")

    st.markdown("""
    <div style="text-align:center;color:#94A3B8;padding:20px;">

    <h3>🛡 SecureVision AI</h3>

    Built with ❤️ using

    <b>PyTorch</b> • <b>EasyOCR</b> • <b>Streamlit</b>

    <br><br>

    <b>Development Team</b>

    <br>

    Sangeeta Singh • Shakshi Bajaj • Vanshika Parashar • Bhuvi Jain

    </div>
    """, unsafe_allow_html=True)



 # Delete the temporary file after processing
     
    temp_file.close() 

    if os.path.exists(temp_file.name):  
        os.remove(temp_file.name)   