import sys
import torchaudio
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset, Dataset
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from raw_dataset import RawWaveFakeDataset
from e4_model import E4MultiScaleCNN


# =====================================
# PATHS
# =====================================

TRAIN_CSV = "results/train.csv"
VAL_CSV = "results/val.csv"

GAN_METADATA = "results/gan_generated_v2.csv"
GAN_DATA_DIR = "gan_data_v2"

CHECKPOINT_PATH = "checkpoints/best_e4_gan_v2.pt"


# =====================================
# TRAINING SETTINGS
# SAME AS ORIGINAL E4
# =====================================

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
# GAN DATASET
# =====================================

class GANDataset(Dataset):

    def __init__(self, metadata_csv):

        self.data = pd.read_csv(
            metadata_csv
        )

        if "path" in self.data.columns:
            self.path_col = "path"

        elif "filepath" in self.data.columns:
            self.path_col = "filepath"

        elif "file_path" in self.data.columns:
            self.path_col = "file_path"

        elif "audio_path" in self.data.columns:
            self.path_col = "audio_path"

        else:
            raise ValueError(
                "Could not find audio path column in GAN metadata."
            )


        if "label" in self.data.columns:
            self.label_col = "label"

        elif "target" in self.data.columns:
            self.label_col = "target"

        elif "class" in self.data.columns:
            self.label_col = "class"

        else:
            raise ValueError(
                "Could not find label column in GAN metadata."
            )


    def __len__(self):

        return len(self.data)


    def __getitem__(self, index):

        row = self.data.iloc[index]

        audio_path = str(
            row[self.path_col]
        )

        label = row[self.label_col]


        # Handle relative paths
        path = Path(audio_path)

        if not path.is_absolute():

            path = Path(
                GAN_DATA_DIR
            ) / path


        waveform, sample_rate = torchaudio.load(
            str(path))


        # ---------------------------------
        # Safety normalization
        # ---------------------------------

        waveform = waveform.float()


        if waveform.dim() == 1:

            waveform = waveform.unsqueeze(0)


        if waveform.dim() == 3:

            waveform = waveform.squeeze(0)


        # Expected: [1, 32000]
        if waveform.shape[0] != 1:

            waveform = waveform.mean(
                dim=0,
                keepdim=True
            )


        # ---------------------------------
        # Exact E4 input length
        # ---------------------------------

        target_length = 32000

        current_length = waveform.shape[-1]


        if current_length > target_length:

            waveform = waveform[
                :,
                :target_length
            ]

        elif current_length < target_length:

            padding = target_length - current_length

            waveform = torch.nn.functional.pad(
                waveform,
                (0, padding)
            )


        # ---------------------------------
        # Per-audio normalization
        # SAME IDEA AS RAW DATASET
        # ---------------------------------

        max_value = waveform.abs().max()

        if max_value > 0:

            waveform = waveform / max_value


        label = float(label)


        return waveform, torch.tensor(
            label,
            dtype=torch.float32
        )


# =====================================
# DATA
# =====================================

print("=" * 70)
print("E4 + GAN-2")
print("=" * 70)


print(f"Device        : {DEVICE}")
print(f"Original train: {TRAIN_CSV}")
print(f"GAN metadata  : {GAN_METADATA}")
print(f"GAN data      : {GAN_DATA_DIR}")


# Original WaveFake training data
original_train_dataset = RawWaveFakeDataset(
    TRAIN_CSV
)


# Original validation data
val_dataset = RawWaveFakeDataset(
    VAL_CSV
)


# GAN-2 generated data
gan_dataset = GANDataset(
    GAN_METADATA
)


# -------------------------------------
# Combine original + GAN data
# -------------------------------------

train_dataset = ConcatDataset(
    [
        original_train_dataset,
        gan_dataset
    ]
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


print()
print(f"Original train samples : {len(original_train_dataset)}")
print(f"GAN-2 samples          : {len(gan_dataset)}")
print(f"Combined train samples : {len(train_dataset)}")
print(f"Validation samples     : {len(val_dataset)}")
print()


# =====================================
# MODEL
# =====================================

model = E4MultiScaleCNN().to(
    DEVICE
)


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


# =====================================
# TRAINING INFO
# =====================================

print("=" * 70)
print("TRAINING")
print("=" * 70)

print(f"Architecture : E4 Multi-Scale Raw CNN")
print(f"Train data   : Original + GAN-2")
print(f"Train samples: {len(train_dataset)}")
print(f"Val samples  : {len(val_dataset)}")
print(f"Batch size   : {BATCH_SIZE}")
print(f"Epochs       : {EPOCHS}")
print(f"Learning Rate: {LEARNING_RATE}")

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


        logits = model(
            waveform
        )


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


        probs = torch.sigmoid(
            logits
        )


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


    train_loss /= len(
        train_dataset
    )


    train_acc = accuracy_score(
        train_labels,
        train_preds
    )


    # =================================
    # VALIDATION
    # ORIGINAL VAL ONLY
    # =================================

    model.eval()

    val_loss = 0.0

    val_preds = []
    val_labels = []


    with torch.no_grad():

        for waveform, labels in val_loader:

            waveform = waveform.to(
                DEVICE
            )

            labels = labels.to(
                DEVICE
            )


            logits = model(
                waveform
            )


            loss = criterion(
                logits,
                labels
            )


            val_loss += (
                loss.item()
                * waveform.size(0)
            )


            probs = torch.sigmoid(
                logits
            )


            preds = (
                probs >= 0.5
            ).long()


            val_preds.extend(
                preds.cpu()
                .numpy()
            )


            val_labels.extend(
                labels.long()
                .cpu()
                .numpy()
            )


    val_loss /= len(
        val_dataset
    )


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


    scheduler.step(
        val_f1
    )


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
            CHECKPOINT_PATH
        )


        print(
            f"  ✓ Best E4+GAN-2 model saved "
            f"(Val F1 = {val_f1:.4f})"
        )


# =====================================
# COMPLETE
# =====================================

print("=" * 70)
print("E4 + GAN-2 TRAINING COMPLETE")
print("=" * 70)

print(
    f"Best Validation F1: {best_f1:.4f}"
)

print(
    f"Checkpoint: {CHECKPOINT_PATH}"
)

print("=" * 70)