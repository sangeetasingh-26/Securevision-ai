import os
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

from src.models.dataset import DocumentDataset
from src.models.model import build_model
from src.models.config import *

# ============================================
# LOAD TEST DATASET
# ============================================

test_dataset = DocumentDataset(TEST_DIR)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("=" * 60)
print("TEST DATASET")
print("=" * 60)
print(f"Total Test Images : {len(test_dataset)}")

# ============================================
# LOAD TRAINED MODEL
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

print("\nModel Loaded Successfully!")
print("Using Device :", DEVICE)

# ============================================
# EVALUATION
# ============================================

true_labels = []
predicted_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        _, predictions = torch.max(outputs, 1)

        predicted_labels.extend(
            predictions.cpu().numpy()
        )

        true_labels.extend(
            labels.numpy()
        )

# ============================================
# METRICS
# ============================================

accuracy = accuracy_score(
    true_labels,
    predicted_labels
)

precision = precision_score(
    true_labels,
    predicted_labels
)

recall = recall_score(
    true_labels,
    predicted_labels
)

f1 = f1_score(
    true_labels,
    predicted_labels
)

print("\n")
print("=" * 60)
print("FINAL TEST RESULTS")
print("=" * 60)

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print("\nClassification Report\n")

print(
    classification_report(
        true_labels,
        predicted_labels,
        target_names=[
            "Genuine",
            "Fake"
        ]
    )
)

# ============================================
# CONFUSION MATRIX
# ============================================

cm = confusion_matrix(
    true_labels,
    predicted_labels
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Genuine",
        "Fake"
    ]
)

disp.plot(cmap="Blues")

os.makedirs(
    "training_results",
    exist_ok=True
)

plt.savefig(
    "training_results/confusion_matrix.png"
)

plt.show()

print("\nConfusion Matrix saved successfully!")