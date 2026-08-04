import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from torchvision import transforms

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from src.models.model import build_model
from src.models.config import *

# ============================================
# IMAGE TRANSFORM
# ============================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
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

print("Model Loaded Successfully!")

# ============================================
# IMAGE PATH
# ============================================

image_path = input("Enter image path : ")

# ============================================
# LOAD IMAGE
# ============================================

rgb_img = cv2.imread(image_path)

rgb_img = cv2.cvtColor(
    rgb_img,
    cv2.COLOR_BGR2RGB
)

rgb_img = cv2.resize(
    rgb_img,
    (224,224)
)

rgb_float = np.float32(rgb_img) / 255

input_tensor = transform(
    Image.fromarray(rgb_img)
).unsqueeze(0)

input_tensor = input_tensor.to(DEVICE)

# ============================================
# PREDICTION
# ============================================

with torch.no_grad():

    output = model(input_tensor)

    prob = torch.softmax(output,1)

    conf,pred = torch.max(prob,1)

classes = [
    "Genuine",
    "Fake"
]

print()

print("Prediction :",classes[pred.item()])

print("Confidence : {:.2f}%".format(
    conf.item()*100
))

# ============================================
# GRADCAM
# ============================================

target_layers = [
    model.features[-3]
]

cam = GradCAM(
    model=model,
    target_layers=target_layers
)

grayscale_cam = cam(
    input_tensor=input_tensor
)[0]

visualization = show_cam_on_image(
    rgb_float,
    grayscale_cam,
    use_rgb=True
)

# ============================================
# SAVE RESULT
# ============================================

cv2.imwrite(
    "training_results/gradcam_result.png",
    cv2.cvtColor(
        visualization,
        cv2.COLOR_RGB2BGR
    )
)

print("\nGradCAM saved successfully!")

plt.figure(figsize=(8, 8))

plt.imshow(visualization)

plt.title("Grad-CAM")

plt.axis("off")

plt.show()