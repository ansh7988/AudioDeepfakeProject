import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

import torch
import numpy as np
from torch.utils.data import DataLoader

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from raw_dataset import RawWaveFakeDataset
from e4_model import E4MultiScaleCNN


# =====================================
# CONFIG
# =====================================

TEST_CSV = "results/test.csv"
CHECKPOINT = "checkpoints/best_e4_gan_v2.pt"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =====================================
# DATASET
# =====================================

dataset = RawWaveFakeDataset(TEST_CSV)

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)


# =====================================
# MODEL
# =====================================

model = E4MultiScaleCNN().to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


# =====================================
# PREDICTIONS
# =====================================

all_probs = []
all_labels = []


with torch.no_grad():

    for waveform, labels in loader:

        waveform = waveform.to(DEVICE)

        logits = model(waveform)

        probs = torch.sigmoid(logits)

        all_probs.extend(
            probs.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )


y_true = np.array(all_labels).astype(int)
y_prob = np.array(all_probs)


# =====================================
# ROC-AUC
# =====================================

auc = roc_auc_score(
    y_true,
    y_prob
)


# =====================================
# THRESHOLD SEARCH
# =====================================

best_threshold = 0.5
best_f1 = 0.0


for threshold in np.arange(
    0.10,
    0.91,
    0.01
):

    preds = (
        y_prob >= threshold
    ).astype(int)

    f1 = f1_score(
        y_true,
        preds,
        zero_division=0
    )

    if f1 > best_f1:

        best_f1 = f1
        best_threshold = threshold


# =====================================
# FINAL PREDICTIONS
# =====================================

y_pred = (
    y_prob >= best_threshold
).astype(int)


# =====================================
# METRICS
# =====================================

accuracy = accuracy_score(
    y_true,
    y_pred
)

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


# =====================================
# CONFUSION MATRIX
# =====================================

cm = confusion_matrix(
    y_true,
    y_pred
)

tn, fp, fn, tp = cm.ravel()


# =====================================
# FAR / FRR
# =====================================

far = fp / (fp + tn)

frr = fn / (fn + tp)


# =====================================
# OUTPUT
# =====================================

print("=" * 70)
print("E4 + GAN-2 TEST RESULTS")
print("=" * 70)

print(f"Test Samples  : {len(dataset)}")
print(f"Best Threshold: {best_threshold:.2f}")
print(f"ROC-AUC       : {auc:.4f}")
print(f"Accuracy      : {accuracy:.4f}")
print(f"Precision     : {precision:.4f}")
print(f"Recall        : {recall:.4f}")
print(f"F1 Score      : {f1:.4f}")
print(f"FAR           : {far:.4f}")
print(f"FRR           : {frr:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("=" * 70)