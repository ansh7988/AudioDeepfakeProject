import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

import torch
import numpy as np
import pandas as pd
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


VAL_CSV = "results/val.csv"
TEST_CSV = "results/test.csv"
CHECKPOINT = "checkpoints/best_e4.pt"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# LOAD MODEL
# ============================================================

model = E4MultiScaleCNN().to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def get_predictions(csv_file):

    dataset = RawWaveFakeDataset(csv_file)

    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0
    )

    probabilities = []
    labels = []

    with torch.no_grad():

        for waveform, batch_labels in loader:

            waveform = waveform.to(DEVICE)

            logits = model(waveform)

            probs = torch.sigmoid(logits)

            probabilities.extend(
                probs.cpu().numpy()
            )

            labels.extend(
                batch_labels.numpy()
            )

    return (
        np.array(probabilities),
        np.array(labels).astype(int)
    )


# ============================================================
# 1. VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("STEP 1 - VALIDATION THRESHOLD SELECTION")
print("=" * 70)

val_prob, val_true = get_predictions(
    VAL_CSV
)


best_threshold = 0.50
best_f1 = -1


for threshold in np.arange(
    0.10,
    0.91,
    0.01
):

    val_pred = (
        val_prob >= threshold
    ).astype(int)

    f1 = f1_score(
        val_true,
        val_pred,
        zero_division=0
    )

    if f1 > best_f1:

        best_f1 = f1
        best_threshold = threshold


print(
    f"Validation Best Threshold : "
    f"{best_threshold:.2f}"
)

print(
    f"Validation F1             : "
    f"{best_f1:.4f}"
)


# ============================================================
# 2. LOCK THRESHOLD
# ============================================================

threshold = best_threshold

print("\nThreshold LOCKED.")
print(
    "This threshold will NOT be changed "
    "using the test set."
)


# ============================================================
# 3. TEST EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("STEP 2 - FINAL TEST EVALUATION")
print("=" * 70)

test_prob, test_true = get_predictions(
    TEST_CSV
)

test_pred = (
    test_prob >= threshold
).astype(int)


auc = roc_auc_score(
    test_true,
    test_prob
)

accuracy = accuracy_score(
    test_true,
    test_pred
)

precision = precision_score(
    test_true,
    test_pred,
    zero_division=0
)

recall = recall_score(
    test_true,
    test_pred,
    zero_division=0
)

f1 = f1_score(
    test_true,
    test_pred,
    zero_division=0
)

cm = confusion_matrix(
    test_true,
    test_pred
)

tn, fp, fn, tp = cm.ravel()

far = fp / (fp + tn)

frr = fn / (fn + tp)


print(f"Test Samples : {len(test_true)}")
print(f"Threshold    : {threshold:.2f}")
print(f"ROC-AUC      : {auc:.4f}")
print(f"Accuracy     : {accuracy:.4f}")
print(f"Precision    : {precision:.4f}")
print(f"Recall       : {recall:.4f}")
print(f"F1 Score     : {f1:.4f}")
print(f"FAR          : {far:.4f}")
print(f"FRR          : {frr:.4f}")

print("\nConfusion Matrix:")
print(cm)


# ============================================================
# 4. CONDITION-WISE EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("STEP 3 - CONDITION-WISE TEST EVALUATION")
print("=" * 70)


test_df = pd.read_csv(TEST_CSV)

# Make sure CSV order matches dataset order
conditions = test_df["condition"].values


for condition in sorted(
    np.unique(conditions)
):

    mask = (
        conditions == condition
    )

    y_true = test_true[mask]

    y_prob = test_prob[mask]

    y_pred = (
        y_prob >= threshold
    ).astype(int)


    condition_auc = roc_auc_score(
        y_true,
        y_prob
    )

    condition_accuracy = accuracy_score(
        y_true,
        y_pred
    )

    condition_precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    condition_recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    condition_f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    cm_condition = confusion_matrix(
        y_true,
        y_pred
    )

    tn_c, fp_c, fn_c, tp_c = (
        cm_condition.ravel()
    )

    far_c = fp_c / (
        fp_c + tn_c
    )

    frr_c = fn_c / (
        fn_c + tp_c
    )


    print(
        f"\nCondition: {condition}"
    )

    print(
        f"Samples    : {len(y_true)}"
    )

    print(
        f"AUC        : {condition_auc:.4f}"
    )

    print(
        f"Accuracy   : {condition_accuracy:.4f}"
    )

    print(
        f"Precision  : {condition_precision:.4f}"
    )

    print(
        f"Recall     : {condition_recall:.4f}"
    )

    print(
        f"F1         : {condition_f1:.4f}"
    )

    print(
        f"FAR        : {far_c:.4f}"
    )

    print(
        f"FRR        : {frr_c:.4f}"
    )

    print(
        "Confusion Matrix:"
    )

    print(cm_condition)


print("\n" + "=" * 70)
print("E4 PROPER EVALUATION COMPLETE")
print("=" * 70)