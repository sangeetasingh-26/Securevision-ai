import os
import torch

# ============================================
# DATASET PATHS
# ============================================

TRAIN_DIR = "dataset/final_train"
VAL_DIR = "dataset/final_validation"
TEST_DIR = "dataset/final_test"

# ============================================
# MODEL
# ============================================

NUM_CLASSES = 2
IMAGE_SIZE = 224

# ============================================
# TRAINING
# ============================================

BATCH_SIZE = 16

EPOCHS = 20

LEARNING_RATE = 0.0001

# ============================================
# DEVICE
# ============================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ============================================
# SAVE PATH
# ============================================

MODEL_DIR = "saved_models"

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)

BEST_MODEL = os.path.join(
    MODEL_DIR,
    "best_model_finetuned.pth"
)