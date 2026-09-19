import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from dataset import WaveFakeDataset
from model import AudioCNN


# =========================
# CONFIG
# =========================

TRAIN_CSV = "results/train.csv"
VAL_CSV = "results/val.csv"

BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 1e-3

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR.mkdir(exist_ok=True)


# =========================
# DATA
# =========================

train_dataset = WaveFakeDataset(TRAIN_CSV)
val_dataset = WaveFakeDataset(VAL_CSV)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=True,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True,
)


# =========================
# MODEL
# =========================

model = AudioCNN().to(DEVICE)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
)


# =========================
# TRAINING
# =========================

best_f1 = 0.0

print("=" * 60)
print("AUDIO DEEPFAKE CNN TRAINING")
print("=" * 60)

print(f"Device       : {DEVICE}")
print(f"Train samples: {len(train_dataset)}")
print(f"Val samples  : {len(val_dataset)}")
print(f"Batch size   : {BATCH_SIZE}")
print(f"Epochs       : {EPOCHS}")
print("=" * 60)


for epoch in range(EPOCHS):

    # -------------------------
    # TRAIN
    # -------------------------

    model.train()

    train_loss = 0.0
    train_preds = []
    train_labels = []

    for mel, labels in train_loader:

        mel = mel.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad()

        logits = model(mel)

        loss = criterion(logits, labels)

        loss.backward()

        optimizer.step()

        train_loss += loss.item() * mel.size(0)

        probabilities = torch.sigmoid(logits)
        predictions = (probabilities >= 0.5).long()

        train_preds.extend(predictions.cpu().numpy())
        train_labels.extend(labels.long().cpu().numpy())

    train_loss /= len(train_dataset)

    train_acc = accuracy_score(
        train_labels,
        train_preds
    )


    # -------------------------
    # VALIDATION
    # -------------------------

    model.eval()

    val_loss = 0.0
    val_preds = []
    val_labels = []

    with torch.no_grad():

        for mel, labels in val_loader:

            mel = mel.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            logits = model(mel)

            loss = criterion(logits, labels)

            val_loss += loss.item() * mel.size(0)

            probabilities = torch.sigmoid(logits)

            predictions = (probabilities >= 0.5).long()

            val_preds.extend(predictions.cpu().numpy())
            val_labels.extend(labels.long().cpu().numpy())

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


    # -------------------------
    # PRINT
    # -------------------------

    print(
        f"Epoch [{epoch + 1:02d}/{EPOCHS}] | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_acc:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_acc:.4f} | "
        f"Precision: {val_precision:.4f} | "
        f"Recall: {val_recall:.4f} | "
        f"F1: {val_f1:.4f}"
    )


    # -------------------------
    # SAVE BEST MODEL
    # -------------------------

    if val_f1 > best_f1:

        best_f1 = val_f1

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "val_f1": val_f1,
                "val_accuracy": val_acc,
                "epoch": epoch + 1,
            },
            CHECKPOINT_DIR / "best_cnn.pt"
        )

        print(
            f"  ✓ Best model saved "
            f"(Val F1 = {val_f1:.4f})"
        )


print("=" * 60)
print(f"Training complete.")
print(f"Best Validation F1: {best_f1:.4f}")
print("=" * 60)