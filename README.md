# 🛡 AI Powered Intelligent Document Fraud Detection

An AI-based document verification system that detects fraudulent Aadhaar cards using Deep Learning, OCR, Image Forensics, and Layout Verification.

---

## 📌 Project Overview

This project aims to automatically verify Aadhaar card authenticity by combining multiple Artificial Intelligence and Computer Vision techniques. Instead of relying only on image classification, the system performs multi-level verification to provide a more reliable decision.

The application is built using **Python**, **PyTorch**, and **Streamlit**, providing a user-friendly interface for uploading and analyzing Aadhaar card images.

---

## ✨ Features

- ✅ Aadhaar Card Detection
- ✅ Deep Learning based Fake/Genuine Classification (EfficientNet-B0)
- ✅ OCR-based Information Extraction (EasyOCR)
- ✅ Aadhaar Number Validation
- ✅ Layout Verification
- ✅ Error Level Analysis (ELA)
- ✅ Fraud Analysis
- ✅ Risk Assessment
- ✅ Final Decision:
  - 🟢 Valid Aadhaar
  - 🟡 Suspicious Aadhaar
  - 🔴 Invalid/Fake Aadhaar

---

## 🏗 Project Architecture

```
Input Image
      │
      ▼
CNN Classification (EfficientNet-B0)
      │
      ▼
OCR Extraction (EasyOCR)
      │
      ▼
Layout Verification
      │
      ▼
Document Verification
      │
      ▼
Error Level Analysis (ELA)
      │
      ▼
Fraud Analysis
      │
      ▼
Final Decision
```

---

## 🧰 Technologies Used

- Python
- PyTorch
- Streamlit
- OpenCV
- EasyOCR
- Pillow (PIL)
- NumPy
- Pandas
- Torchvision

---

## 📂 Project Structure

```
AI-Document-Fraud-Detection/
│
├── app.py
├── assets/
├── models/
├── saved_models/
├── src/
│   ├── fraud/
│   ├── forensics/
│   ├── layout/
│   ├── models/
│   ├── ocr/
│   └── verification/
│
├── sample_images/
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/AI-Document-Fraud-Detection.git

cd AI-Document-Fraud-Detection
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it:

Windows

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

---

## 🖼 Sample Output

The application provides:

- CNN Prediction
- OCR Extracted Information
- Layout Verification
- Error Level Analysis
- Document Verification
- Fraud Analysis
- Risk Level
- Final Decision

---

## 📊 Model

- Model: EfficientNet-B0
- Framework: PyTorch
- Transfer Learning: Yes
- Classification:
  - Genuine
  - Fake

---

## 📁 Dataset

**The dataset is not included in this repository.**

The dataset used for training contains sensitive Aadhaar card information and is kept private to protect personal data and privacy.

If you wish to reproduce this work, you may use publicly available document forgery datasets or create your own dataset while complying with applicable privacy regulations.

---

## 🔒 Privacy Notice

This repository does **not** contain:

- Real Aadhaar card images
- Personal identity information
- Sensitive datasets

---

## 📈 Future Improvements

- QR Code Verification
- Face Matching
- UIDAI Integration
- Support for PAN Card
- Passport Verification
- Driving License Verification
- Mobile Application Deployment

---

## 👨‍💻 Developer

**Bhuvi Jain**

B.Tech Artificial Intelligence & Data Science

**Sangeeta Singh**

B.Tech Computer Science
& Engineering 

**Shakshi Bajaj**

B.Tech Computer Science
& Engineering

**Vanshika Parashar**

B.Tech Computer Science
& Engineering (Artificial Intelligence )


---

## 👨‍🏫 Project Guide

**Mr. Rajeshvar Gupta**

---

## 📜 License

This project is developed for academic purposes as a B.Tech Major Project.
