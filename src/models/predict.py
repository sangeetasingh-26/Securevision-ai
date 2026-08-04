import os
import torch
from PIL import Image
from torchvision import transforms

from src.models.model import build_model
from src.models.config import *

# ============================================
# IMAGE TRANSFORM
# ============================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ============================================
# LOAD MODEL
# ============================================

model = build_model()

model.load_state_dict(
    torch.load(
        BEST_MODEL,
        map_location=DEVICE
    )
)

model.to(DEVICE)

model.eval()

print("✅ Model Loaded Successfully")

# ============================================
# ENTER IMAGE PATH
# ============================================

while True:
    image_path = input("\nEnter image path: ").strip()

    if os.path.exists(image_path):
        break

    print("❌ File not found! Please enter a valid path.")

# ============================================
# LOAD IMAGE
# ============================================

image = Image.open(image_path).convert("RGB")

image = transform(image)

image = image.unsqueeze(0)

image = image.to(DEVICE)

# ============================================
# PREDICTION
# ============================================

with torch.no_grad():

    output = model(image)

    probability = torch.softmax(output, dim=1)

    confidence, prediction = torch.max(probability, 1)

classes = [
    "Genuine",
    "Fake"
]

print("\n" + "="*50)

print("Prediction :", classes[prediction.item()])

print("Confidence : {:.2f}%".format(
    confidence.item()*100
))

print("="*50)