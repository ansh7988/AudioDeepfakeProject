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

from raw_dataset import RawWaveFakeDataset
from e4_model import E4MultiScaleCNN


TRAIN_CSV = "results/train.csv"
VAL_CSV = "results/val.csv"

BATCH_SIZE = 32
EPOCHS = 12
LEARNING_RATE = 5e-4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

Path("checkpoints").mkdir(
    exist_ok=True
)


# =====================================
# DATA
# =====================================

train_dataset = RawWaveFakeDataset(
    TRAIN_CSV
)

val_dataset = RawWaveFakeDataset(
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


# =====================================
# MODEL
# =====================================

model = E4MultiScaleCNN().to(DEVICE)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2
)

best_f1 = 0.0


print("=" * 70)
print("E4 - MULTI-SCALE RAW CNN")
print("=" * 70)

print(f"Device        : {DEVICE}")
print(f"Train samples : {len(train_dataset)}")
print(f"Val samples   : {len(val_dataset)}")
print(f"Batch size    : {BATCH_SIZE}")
print(f"Epochs        : {EPOCHS}")
print(f"Learning Rate : {LEARNING_RATE}")

print("=" * 70)


# =====================================
# TRAIN
# =====================================

for epoch in range(EPOCHS):

    model.train()

    train_loss = 0.0
    train_preds = []
    train_labels = []


    for waveform, labels in train_loader:

        waveform = waveform.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad()

        logits = model(waveform)

        loss = criterion(
            logits,
            labels
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0
        )

        optimizer.step()

        train_loss += (
            loss.item()
            * waveform.size(0)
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


    # =================================
    # VALIDATION
    # =================================

    model.eval()

    val_loss = 0.0
    val_preds = []
    val_labels = []


    with torch.no_grad():

        for waveform, labels in val_loader:

            waveform = waveform.to(DEVICE)

            labels = labels.to(DEVICE)

            logits = model(waveform)

            loss = criterion(
                logits,
                labels
            )

            val_loss += (
                loss.item()
                * waveform.size(0)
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


    scheduler.step(val_f1)


    current_lr = optimizer.param_groups[0]["lr"]


    print(
        f"Epoch [{epoch+1:02d}/{EPOCHS}] | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_acc:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_acc:.4f} | "
        f"Precision: {val_precision:.4f} | "
        f"Recall: {val_recall:.4f} | "
        f"F1: {val_f1:.4f} | "
        f"LR: {current_lr:.6f}"
    )


    # =================================
    # SAVE BEST
    # =================================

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
            "checkpoints/best_e4.pt"
        )

        print(
            f"  ✓ Best E4 model saved "
            f"(Val F1 = {val_f1:.4f})"
        )


print("=" * 70)
print("E4 Training Complete")
print(f"Best Validation F1: {best_f1:.4f}")
print("=" * 70)