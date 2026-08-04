import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve, auc
from sklearn.metrics import classification_report

from tensorflow.keras import layers
from tensorflow.keras import Sequential

from tensorflow.keras.applications import EfficientNetB0

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    TensorBoard
)

from tensorflow.keras.optimizers import Adam

# ============================================================
# PROJECT SETTINGS
# ============================================================

TRAIN_DIR = "dataset/final_train"
VALID_DIR = "dataset/final_validation"
TEST_DIR = "dataset/final_test"

IMAGE_SIZE = (224, 224)

BATCH_SIZE = 32

EPOCHS = 20

SEED = 42

AUTOTUNE = tf.data.AUTOTUNE

# ============================================================
# CREATE OUTPUT FOLDERS
# ============================================================

os.makedirs("models", exist_ok=True)

os.makedirs("results", exist_ok=True)

os.makedirs("logs", exist_ok=True)

print("=" * 60)
print("AI DOCUMENT FRAUD DETECTION")
print("=" * 60)

print("TensorFlow :", tf.__version__)

# ============================================================
# LOAD DATASET
# ============================================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=SEED,
    label_mode="binary"
)

class_names = train_ds.class_names

val_ds = tf.keras.utils.image_dataset_from_directory(
    VALID_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
    label_mode="binary"
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
    label_mode="binary"
)

print("\nClasses :", class_names)

# ============================================================
# CACHE + PREFETCH
# ============================================================

train_ds = train_ds.cache().shuffle(1000).prefetch(AUTOTUNE)

val_ds = val_ds.cache().prefetch(AUTOTUNE)

test_ds = test_ds.cache().prefetch(AUTOTUNE)

print("\nDataset Loaded Successfully!")

print("\nTrain Batches :", tf.data.experimental.cardinality(train_ds).numpy())

print("Validation Batches :", tf.data.experimental.cardinality(val_ds).numpy())

print("Test Batches :", tf.data.experimental.cardinality(test_ds).numpy())

# ============================================================
# DATA AUGMENTATION
# ============================================================

data_augmentation = Sequential([

    layers.RandomFlip(
        "horizontal"
    ),

    layers.RandomRotation(
        0.08
    ),

    layers.RandomZoom(
        0.10
    ),

    layers.RandomTranslation(
        height_factor=0.05,
        width_factor=0.05
    ),

    layers.RandomContrast(
        0.10
    ),

], name="Data_Augmentation")

print("\nData Augmentation Layer Created Successfully!")

# ============================================================
# BUILD EFFICIENTNET MODEL
# ============================================================

print("\nBuilding EfficientNetB0 Model...")

base_model = EfficientNetB0(

    include_top=False,

    weights="imagenet",

    input_shape=(224,224,3)

)

# Freeze pretrained weights
# Freeze the entire model first
base_model.trainable = True

# Freeze all layers except the last 30
for layer in base_model.layers[:-30]:
    layer.trainable = False

# ============================================================
# BUILD FINAL MODEL
# ============================================================

model = Sequential([

    layers.Input(shape=(224,224,3)),

    data_augmentation,

    layers.Rescaling(1./255),

    base_model,

    layers.GlobalAveragePooling2D(),

    layers.BatchNormalization(),

    layers.Dropout(0.40),

    layers.Dense(

        256,

        activation="relu"

    ),

    layers.BatchNormalization(),

    layers.Dropout(0.30),

    layers.Dense(

        128,

        activation="relu"

    ),

    layers.Dropout(0.20),

    layers.Dense(

        1,

        activation="sigmoid"

    )

])

print("\nModel Created Successfully!")

model.summary()

# ============================================================
# COMPILE MODEL
# ============================================================

print("\nCompiling Model...")

optimizer = Adam(
    learning_rate=1e-5
)

model.compile(

    optimizer=optimizer,

    loss=tf.keras.losses.BinaryCrossentropy(),

    metrics=[

        tf.keras.metrics.BinaryAccuracy(
            name="accuracy"
        ),

        tf.keras.metrics.Precision(
            name="precision"
        ),

        tf.keras.metrics.Recall(
            name="recall"
        ),

        tf.keras.metrics.AUC(
            name="auc"
        )

    ]

)

print("Model Compiled Successfully!")

# ============================================================
# CALLBACKS
# ============================================================

print("\nCreating Callbacks...")

callbacks = [

    # --------------------------------------------------------
    # Stop training if validation loss doesn't improve
    # --------------------------------------------------------

    EarlyStopping(

        monitor="val_loss",

        patience=5,

        restore_best_weights=True,

        verbose=1

    ),

    # --------------------------------------------------------
    # Save only the best model
    # --------------------------------------------------------

    ModelCheckpoint(

        filepath="models/best_model.keras",

        monitor="val_accuracy",

        save_best_only=True,

        save_weights_only=False,

        mode="max",

        verbose=1

    ),

    # --------------------------------------------------------
    # Reduce Learning Rate if model stops improving
    # --------------------------------------------------------

    ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.2,

        patience=3,

        min_lr=1e-7,

        verbose=1

    ),

    # --------------------------------------------------------
    # TensorBoard Logs
    # --------------------------------------------------------

    TensorBoard(

        log_dir="logs",

        histogram_freq=1,

        write_graph=True,

        write_images=True

    )

]

print("Callbacks Ready!")

# ============================================================
# TRAIN MODEL
# ============================================================

print("\n" + "=" * 60)
print("TRAINING STARTED")
print("=" * 60)

history = model.fit(

    train_ds,

    validation_data=val_ds,

    epochs=EPOCHS,

    callbacks=callbacks,

    verbose=1

)

print("\n" + "=" * 60)
print("TRAINING COMPLETED")
print("=" * 60)

# ============================================================
# SAVE FINAL MODEL
# ============================================================

print("\n" + "=" * 60)
print("SAVING FINAL MODEL")
print("=" * 60)

MODEL_PATH = os.path.join("models", "final_model.keras")

try:

    model.save(MODEL_PATH)

    print("\nFinal Model Saved Successfully!")

    print("Location :", MODEL_PATH)

except Exception as e:

    print("\nError Saving Model")

    print(e)

    # ============================================================
# EVALUATE MODEL
# ============================================================

print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

# Evaluate on test dataset
results = model.evaluate(
    test_ds,
    verbose=1
)

print("\n" + "=" * 60)
print("TEST RESULTS")
print("=" * 60)

print(f"Test Loss      : {results[0]:.4f}")
print(f"Test Accuracy  : {results[1]*100:.2f}%")
print(f"Precision      : {results[2]:.4f}")
print(f"Recall         : {results[3]:.4f}")
print(f"AUC Score      : {results[4]:.4f}")

# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("MODEL PERFORMANCE SUMMARY")
print("=" * 60)

print(f"""
Dataset Summary
-------------------------------
Training Images    : 2184
Validation Images  : 272
Testing Images     : 274

Performance
-------------------------------
Accuracy  : {results[1]*100:.2f}%
Precision : {results[2]:.4f}
Recall    : {results[3]:.4f}
AUC        : {results[4]:.4f}
""")

import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ============================================================
# MODULE 9
# CONFUSION MATRIX
# ============================================================

print("\n" + "=" * 60)
print("GENERATING CONFUSION MATRIX")
print("=" * 60)

# True Labels
y_true = []

# Predicted Labels
y_pred = []

# Collect true labels
for images, labels in test_ds:
    y_true.extend(labels.numpy().flatten())

# Predict probabilities
predictions = model.predict(test_ds, verbose=0)

# Convert probabilities to class labels
y_pred = (predictions > 0.5).astype(int).flatten()

# Generate confusion matrix
cm = confusion_matrix(y_true, y_pred)

print("\nConfusion Matrix")
print(cm)

# Display confusion matrix
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Fake", "Genuine"]
)

fig, ax = plt.subplots(figsize=(6, 6))

disp.plot(
    cmap="Blues",
    ax=ax,
    colorbar=False
)

plt.title("Confusion Matrix")

plt.tight_layout()

plt.savefig(
    os.path.join("results", "confusion_matrix.png"),
    dpi=300
)

plt.close()

print("\nConfusion Matrix Saved Successfully!")

# ============================================================
# MODULE 10
# ROC CURVE
# ============================================================

print("\n" + "=" * 60)
print("GENERATING ROC CURVE")
print("=" * 60)

# Get true labels
y_true = []

for images, labels in test_ds:
    y_true.extend(labels.numpy().flatten())

y_true = np.array(y_true)

# Get prediction probabilities
y_scores = model.predict(test_ds, verbose=0).flatten()

# Compute ROC Curve
fpr, tpr, thresholds = roc_curve(y_true, y_scores)

# Compute AUC Score
roc_auc = auc(fpr, tpr)

print(f"\nROC AUC Score : {roc_auc:.4f}")

# Plot ROC Curve
plt.figure(figsize=(7,6))

plt.plot(
    fpr,
    tpr,
    linewidth=2,
    label=f"AUC = {roc_auc:.4f}"
)

# Random classifier reference
plt.plot(
    [0,1],
    [0,1],
    linestyle="--",
    linewidth=2,
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend(loc="lower right")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join("results", "roc_curve.png"),
    dpi=300
)

plt.close()

print("\nROC Curve Saved Successfully!")


# ============================================================
# MODULE 11
# TRAINING GRAPHS
# ============================================================

print("\n" + "=" * 60)
print("GENERATING TRAINING GRAPHS")
print("=" * 60)

# ------------------------------------------------------------
# Accuracy Graph
# ------------------------------------------------------------

plt.figure(figsize=(8,6))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy",
    linewidth=2
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy",
    linewidth=2
)

plt.title("Training vs Validation Accuracy", fontsize=14)

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.grid(True)

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join("results", "accuracy_plot.png"),
    dpi=300
)

plt.close()

print("Accuracy Graph Saved Successfully!")

# ------------------------------------------------------------
# Loss Graph
# ------------------------------------------------------------

plt.figure(figsize=(8,6))

plt.plot(
    history.history["loss"],
    label="Training Loss",
    linewidth=2
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss",
    linewidth=2
)

plt.title("Training vs Validation Loss", fontsize=14)

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.grid(True)

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join("results", "loss_plot.png"),
    dpi=300
)

plt.close()

print("Loss Graph Saved Successfully!")

# ------------------------------------------------------------
# Precision Graph
# ------------------------------------------------------------

if "precision" in history.history:

    plt.figure(figsize=(8,6))

    plt.plot(
        history.history["precision"],
        label="Training Precision",
        linewidth=2
    )

    plt.plot(
        history.history["val_precision"],
        label="Validation Precision",
        linewidth=2
    )

    plt.title("Training vs Validation Precision")

    plt.xlabel("Epoch")

    plt.ylabel("Precision")

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        os.path.join("results", "precision_plot.png"),
        dpi=300
    )

    plt.close()

    print("Precision Graph Saved Successfully!")

# ------------------------------------------------------------
# Recall Graph
# ------------------------------------------------------------

if "recall" in history.history:

    plt.figure(figsize=(8,6))

    plt.plot(
        history.history["recall"],
        label="Training Recall",
        linewidth=2
    )

    plt.plot(
        history.history["val_recall"],
        label="Validation Recall",
        linewidth=2
    )

    plt.title("Training vs Validation Recall")

    plt.xlabel("Epoch")

    plt.ylabel("Recall")

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        os.path.join("results", "recall_plot.png"),
        dpi=300
    )

    plt.close()

    print("Recall Graph Saved Successfully!")

print("\nTraining Graphs Generated Successfully!")

# ============================================================
# MODULE 12
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 60)
print("GENERATING CLASSIFICATION REPORT")
print("=" * 60)

# ------------------------------------------------------------
# TRUE LABELS
# ------------------------------------------------------------

y_true = []

for images, labels in test_ds:
    y_true.extend(labels.numpy().astype(int).flatten())

y_true = np.array(y_true)

# ------------------------------------------------------------
# PREDICTIONS
# ------------------------------------------------------------

y_prob = model.predict(test_ds, verbose=0)

y_pred = (y_prob > 0.5).astype(int).flatten()

# ------------------------------------------------------------
# CLASSIFICATION REPORT
# ------------------------------------------------------------

report = classification_report(

    y_true,

    y_pred,

    target_names=["Fake", "Genuine"],

    digits=4

)

print("\nClassification Report\n")

print(report)

# ------------------------------------------------------------
# SAVE REPORT
# ------------------------------------------------------------

report_path = os.path.join(
    "results",
    "classification_report.txt"
)

with open(report_path, "w") as f:

    f.write("AI DOCUMENT FRAUD DETECTION\n\n")

    f.write(report)

print("\nClassification Report Saved Successfully!")

print("Location :", report_path)

# ------------------------------------------------------------
# FINISHED
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("PROJECT TRAINING PIPELINE COMPLETED")
print("=" * 60)

print("""
Generated Files

✔ best_model.keras
✔ final_model.keras

✔ accuracy_plot.png
✔ loss_plot.png
✔ precision_plot.png
✔ recall_plot.png

✔ confusion_matrix.png
✔ roc_curve.png

✔ classification_report.txt
""")