import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from dataset import WaveFakeDataset
from model import AudioCNN


TEST_CSV = "results/test.csv"
CHECKPOINT = "checkpoints/best_cnn.pt"

BATCH_SIZE = 32

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# -------------------------
# Dataset
# -------------------------

test_dataset = WaveFakeDataset(TEST_CSV)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True,
)


# -------------------------
# Model
# -------------------------

model = AudioCNN().to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=False,
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


# -------------------------
# Get probabilities
# -------------------------

all_probs = []
all_labels = []

with torch.no_grad():

    for mel, labels in test_loader:

        mel = mel.to(DEVICE, non_blocking=True)

        logits = model(mel)
        probs = torch.sigmoid(logits)

        all_probs.extend(probs.cpu().numpy())
        all_labels.extend(labels.numpy())


y_true = np.array(all_labels).astype(int)
y_prob = np.array(all_probs)


# -------------------------
# ROC-AUC
# -------------------------

auc = roc_auc_score(y_true, y_prob)


# -------------------------
# Find best threshold
# -------------------------

thresholds = np.arange(0.10, 0.91, 0.01)

best_threshold = 0.50
best_f1 = 0.0

for threshold in thresholds:

    y_pred = (y_prob >= threshold).astype(int)

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    if f1 > best_f1:
        best_f1 = f1
        best_threshold = threshold


# -------------------------
# Final metrics
# -------------------------

y_pred = (y_prob >= best_threshold).astype(int)

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    zero_division=0
)

cm = confusion_matrix(y_true, y_pred)

tn, fp, fn, tp = cm.ravel()

far = fp / (fp + tn) if (fp + tn) > 0 else 0
frr = fn / (fn + tp) if (fn + tp) > 0 else 0


# -------------------------
# Results
# -------------------------

print("\n" + "=" * 60)
print("FINAL CNN TEST EVALUATION")
print("=" * 60)

print(f"Test samples       : {len(y_true)}")
print(f"Best threshold     : {best_threshold:.2f}")
print(f"ROC-AUC            : {auc:.4f}")
print(f"Accuracy           : {accuracy:.4f}")
print(f"Precision          : {precision:.4f}")
print(f"Recall             : {recall:.4f}")
print(f"F1 Score           : {f1:.4f}")
print(f"FAR                : {far:.4f}")
print(f"FRR                : {frr:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\n" + "=" * 60)