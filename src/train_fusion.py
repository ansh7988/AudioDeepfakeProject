import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from fusion_dataset import FusionWaveFakeDataset
from fusion_model import FusionCNN


TRAIN_CSV = "results/train.csv"
VAL_CSV = "results/val.csv"

BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 1e-3

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

Path("checkpoints").mkdir(
    exist_ok=True
)


# =========================================
# DATA
# =========================================

train_dataset = FusionWaveFakeDataset(
    TRAIN_CSV
)

val_dataset = FusionWaveFakeDataset(
    VAL_CSV
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)


# =========================================
# MODEL
# =========================================

model = FusionCNN().to(DEVICE)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

best_f1 = 0.0


print("=" * 65)
print("E2 - RAW + LOG-MEL FUSION CNN")
print("=" * 65)

print(f"Device        : {DEVICE}")
print(f"Train samples : {len(train_dataset)}")
print(f"Val samples   : {len(val_dataset)}")
print(f"Batch size    : {BATCH_SIZE}")
print(f"Epochs        : {EPOCHS}")

print("=" * 65)


# =========================================
# TRAINING
# =========================================

for epoch in range(EPOCHS):

    model.train()

    train_loss = 0.0
    train_preds = []
    train_labels = []

    for raw, mel, labels in train_loader:

        raw = raw.to(
            DEVICE,
            non_blocking=True
        )

        mel = mel.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad()

        logits = model(
            raw,
            mel
        )

        loss = criterion(
            logits,
            labels
        )

        loss.backward()

        optimizer.step()

        train_loss += (
            loss.item()
            * raw.size(0)
        )

        probs = torch.sigmoid(logits)

        preds = (
            probs >= 0.5
        ).long()

        train_preds.extend(
            preds.detach()
            .cpu()
            .numpy()
        )

        train_labels.extend(
            labels.long()
            .cpu()
            .numpy()
        )


    train_loss /= len(train_dataset)

    train_acc = accuracy_score(
        train_labels,
        train_preds
    )


    # =====================================
    # VALIDATION
    # =====================================

    model.eval()

    val_loss = 0.0
    val_preds = []
    val_labels = []

    with torch.no_grad():

        for raw, mel, labels in val_loader:

            raw = raw.to(DEVICE)

            mel = mel.to(DEVICE)

            labels = labels.to(DEVICE)

            logits = model(
                raw,
                mel
            )

            loss = criterion(
                logits,
                labels
            )

            val_loss += (
                loss.item()
                * raw.size(0)
            )

            probs = torch.sigmoid(logits)

            preds = (
                probs >= 0.5
            ).long()

            val_preds.extend(
                preds.cpu().numpy()
            )

            val_labels.extend(
                labels.long()
                .cpu()
                .numpy()
            )


    val_loss /= len(val_dataset)

    val_acc = accuracy_score(
        val_labels,
        val_preds
    )

    val_precision = precision_score(
        val_labels,
        val_preds,
        zero_division=0
    )

    val_recall = recall_score(
        val_labels,
        val_preds,
        zero_division=0
    )

    val_f1 = f1_score(
        val_labels,
        val_preds,
        zero_division=0
    )


    print(
        f"Epoch [{epoch+1:02d}/{EPOCHS}] | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_acc:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_acc:.4f} | "
        f"Precision: {val_precision:.4f} | "
        f"Recall: {val_recall:.4f} | "
        f"F1: {val_f1:.4f}"
    )


    # =====================================
    # SAVE BEST MODEL
    # =====================================

    if val_f1 > best_f1:

        best_f1 = val_f1

        torch.save(
            {
                "model_state_dict":
                    model.state_dict(),

                "val_f1":
                    val_f1,

                "val_accuracy":
                    val_acc,

                "epoch":
                    epoch + 1
            },
            "checkpoints/best_fusion_cnn.pt"
        )

        print(
            f"  ✓ Best Fusion model saved "
            f"(Val F1 = {val_f1:.4f})"
        )


print("=" * 65)
print("E2 Training Complete")
print(f"Best Validation F1: {best_f1:.4f}")
print("=" * 65)