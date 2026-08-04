import os
import copy
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

import matplotlib.pyplot as plt

from tqdm import tqdm

from src.models.dataset import DocumentDataset
from src.models.model import build_model
from src.models.config import *

# ============================================
# FINETUNE SETTINGS
# ============================================

EPOCHS = 5
BATCH_SIZE = 8
LEARNING_RATE = 1e-5

# ============================================
# LOAD DATASETS
# ============================================

train_dataset = DocumentDataset("dataset/finetune/train")

val_dataset = DocumentDataset("dataset/finetune/validation")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("=" * 60)
print("DATASET LOADED")
print("=" * 60)

print("Training Images :", len(train_dataset))
print("Validation Images :", len(val_dataset))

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

model = model.to(DEVICE)

print("✅ Previous Best Model Loaded")

print("\nUsing Device :", DEVICE)

# ============================================
# FREEZE FEATURE EXTRACTOR
# ============================================

for param in model.features.parameters():
    param.requires_grad = False

print("✅ Feature Extractor Frozen")

# ============================================
# CLASS WEIGHTS
# ============================================

weights = torch.tensor(
    [1.28, 0.82],
    dtype=torch.float32
).to(DEVICE)

criterion = nn.CrossEntropyLoss(
    weight=weights
)

# ============================================
# OPTIMIZER
# ============================================

optimizer = optim.Adam(
    model.classifier.parameters(),
    lr=LEARNING_RATE
)

# ============================================
# LR SCHEDULER
# ============================================

scheduler = ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2
)

# ============================================
# TRAINING HISTORY
# ============================================

train_loss_history = []
val_loss_history = []

train_acc_history = []
val_acc_history = []

# ============================================
# EARLY STOPPING
# ============================================

best_accuracy = 0.0
best_model = copy.deepcopy(model.state_dict())

patience = 5
counter = 0

# ============================================
# TRAINING
# ============================================

start_time = time.time()

for epoch in range(EPOCHS):

    print("\n" + "=" * 60)
    print(f"Epoch {epoch+1}/{EPOCHS}")
    print("=" * 60)

    # -----------------------------
    # TRAIN
    # -----------------------------

    model.train()

    running_loss = 0
    running_correct = 0
    total = 0

    progress = tqdm(train_loader)

    for images, labels in progress:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        running_correct += (predicted == labels).sum().item()

        total += labels.size(0)

        progress.set_description(
            f"Loss {loss.item():.4f}"
        )

    train_loss = running_loss / len(train_loader)

    train_acc = running_correct / total

    train_loss_history.append(train_loss)

    train_acc_history.append(train_acc)

    # -----------------------------
    # VALIDATION
    # -----------------------------

    model.eval()

    val_loss = 0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            _, predicted = torch.max(outputs, 1)

            val_correct += (predicted == labels).sum().item()

            val_total += labels.size(0)

    val_loss /= len(val_loader)

    val_acc = val_correct / val_total

    val_loss_history.append(val_loss)

    val_acc_history.append(val_acc)

    scheduler.step(val_loss)

    print(f"\nTrain Loss : {train_loss:.4f}")
    print(f"Train Acc  : {train_acc:.4f}")

    print(f"Val Loss   : {val_loss:.4f}")
    print(f"Val Acc    : {val_acc:.4f}")

    # -----------------------------
    # SAVE BEST MODEL
    # -----------------------------

    if val_acc > best_accuracy:

        best_accuracy = val_acc

        best_model = copy.deepcopy(
            model.state_dict()
        )

        torch.save(
            best_model,
            "saved_models/best_model_finetuned.pth"
            )
        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_accuracy": best_accuracy
        }

        torch.save(
            checkpoint,
            f"saved_models/checkpoint_epoch_{epoch+1}.pth"
        )

        print("\n✅ Best Model Saved")

        counter = 0

    else:

        counter += 1

    # -----------------------------
    # EARLY STOPPING
    # -----------------------------

    if counter >= patience:

        print("\nEarly Stopping Triggered")

        break

# ============================================
# TRAINING COMPLETED
# ============================================

end_time = time.time()

training_time = (end_time - start_time) / 60

print("\n" + "=" * 60)
print("TRAINING COMPLETED")
print("=" * 60)

print(f"Best Validation Accuracy : {best_accuracy:.4f}")

print(f"Training Time : {training_time:.2f} minutes")

# ============================================
# LOAD BEST MODEL
# ============================================

model.load_state_dict(best_model)

# ============================================
# SAVE TRAINING CURVES
# ============================================

os.makedirs(
    "training_results",
    exist_ok=True
)

# Accuracy Plot

plt.figure(figsize=(8,5))

plt.plot(
    train_acc_history,
    label="Train Accuracy"
)

plt.plot(
    val_acc_history,
    label="Validation Accuracy"
)

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.title("Training Accuracy")

plt.legend()

plt.grid(True)

plt.savefig(
    "training_results/accuracy.png"
)

plt.close()

# Loss Plot

plt.figure(figsize=(8,5))

plt.plot(
    train_loss_history,
    label="Train Loss"
)

plt.plot(
    val_loss_history,
    label="Validation Loss"
)

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.title("Training Loss")

plt.legend()

plt.grid(True)

plt.savefig(
    "training_results/loss.png"
)

plt.close()

print("\nTraining graphs saved.")

print("Accuracy Graph : training_results/accuracy.png")

print("Loss Graph : training_results/loss.png")

print("Best Model : saved_models/best_model_finetuned.pth")

print("=" * 60)