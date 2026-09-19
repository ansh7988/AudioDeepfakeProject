import os
import torch

from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from condition_dataset import ConditionDataset
from e4_model import E4MultiScaleCNN


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 32
EPOCHS = 15
LR = 5e-4

os.makedirs(
    "checkpoints",
    exist_ok=True
)


# ==========================================
# DATA
# ==========================================

train_dataset = ConditionDataset(
    "results/train.csv"
)

val_dataset = ConditionDataset(
    "results/val.csv"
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


# ==========================================
# MODEL
# ==========================================

model = E4MultiScaleCNN().to(DEVICE)


# reduction='none' gives individual loss
# for every sample
criterion = torch.nn.BCEWithLogitsLoss(
    reduction="none"
)


optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=1e-4
)


scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2
)


best_f1 = 0.0


# ==========================================
# TRAIN
# ==========================================

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0

    train_preds = []
    train_labels = []


    for x, y, weights in train_loader:

        x = x.to(
            DEVICE,
            non_blocking=True
        )

        y = y.to(
            DEVICE,
            non_blocking=True
        )

        weights = weights.to(
            DEVICE,
            non_blocking=True
        )


        optimizer.zero_grad()


        logits = model(x).view(-1)


        # Individual BCE loss
        losses = criterion(
            logits,
            y
        )


        # Apply condition weights
        loss = (
            losses * weights
        ).mean()


        loss.backward()


        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0
        )


        optimizer.step()


        total_loss += loss.item()


        probs = torch.sigmoid(
            logits
        )


        train_preds.extend(
            (probs >= 0.5)
            .int()
            .cpu()
            .numpy()
        )

        train_labels.extend(
            y.int()
            .cpu()
            .numpy()
        )


    train_acc = accuracy_score(
        train_labels,
        train_preds
    )


    # ======================================
    # VALIDATION
    # ======================================

    model.eval()

    val_probs = []
    val_labels = []

    val_loss = 0.0


    with torch.no_grad():

        for x, y, weights in val_loader:

            x = x.to(
                DEVICE,
                non_blocking=True
            )

            y = y.to(
                DEVICE,
                non_blocking=True
            )

            logits = model(x).view(-1)


            # Normal validation loss
            # NO condition weighting here
            losses = torch.nn.functional.binary_cross_entropy_with_logits(
                logits,
                y,
                reduction="none"
            )

            val_loss += losses.mean().item()


            probs = torch.sigmoid(
                logits
            )


            val_probs.extend(
                probs.cpu().numpy()
            )

            val_labels.extend(
                y.cpu().numpy()
            )


    # ======================================
    # VALIDATION THRESHOLD
    # ======================================

    best_threshold = 0.5
    epoch_best_f1 = 0.0


    for threshold in [
        i / 100
        for i in range(30, 71)
    ]:

        preds = [
            1 if p >= threshold else 0
            for p in val_probs
        ]


        f1 = f1_score(
            val_labels,
            preds,
            zero_division=0
        )


        if f1 > epoch_best_f1:

            epoch_best_f1 = f1
            best_threshold = threshold


    val_preds = [
        1 if p >= best_threshold else 0
        for p in val_probs
    ]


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


    scheduler.step(
        epoch_best_f1
    )


    print(
        f"Epoch {epoch+1:02d}/{EPOCHS} | "
        f"Train Loss {total_loss / len(train_loader):.4f} | "
        f"Train Acc {train_acc:.4f} | "
        f"Val Loss {val_loss / len(val_loader):.4f} | "
        f"Val Acc {val_acc:.4f} | "
        f"Val P {val_precision:.4f} | "
        f"Val R {val_recall:.4f} | "
        f"Val F1 {epoch_best_f1:.4f} | "
        f"Threshold {best_threshold:.2f}"
    )


    # ======================================
    # SAVE BEST
    # ======================================

    if epoch_best_f1 > best_f1:

        best_f1 = epoch_best_f1


        torch.save(
            {
                "model_state_dict":
                    model.state_dict(),

                "threshold":
                    best_threshold,

                "val_f1":
                    best_f1
            },
            "checkpoints/best_e5.pt"
        )


        print(
            f"  ✓ Saved best model "
            f"(Val F1 = {best_f1:.4f})"
        )


print("\nTraining complete.")

print(
    f"Best Validation F1: {best_f1:.4f}"
)