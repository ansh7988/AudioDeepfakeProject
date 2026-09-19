import os
import glob
import random
import numpy as np
import torch
import torchaudio

from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from e4_model import E4MultiScaleCNN


# ============================================================
# CONFIG
# ============================================================

REAL_DIR = r"E:\AudioDeepfakeProject\external_dataset\real"
FAKE_DIR = r"E:\AudioDeepfakeProject\external_dataset\fake"

BASE_CHECKPOINT = r"E:\AudioDeepfakeProject\checkpoints\best_e4_gan_v2.pt"
OUTPUT_CHECKPOINT = r"E:\AudioDeepfakeProject\checkpoints\best_e4_gan_external.pt"

TARGET_SR = 16000
CHUNK_SECONDS = 2
CHUNK_SAMPLES = TARGET_SR * CHUNK_SECONDS

BATCH_SIZE = 16
EPOCHS = 15

# Small LR because we are fine-tuning an already trained E4+GAN-2 model
LR = 1e-5
WEIGHT_DECAY = 1e-4

VAL_REAL = 10
VAL_FAKE = 10

SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# SEED
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# GET FILES
# ============================================================

def get_files(directory):

    files = []

    for ext in ["*.wav", "*.ogg", "*.mp3"]:
        files.extend(
            glob.glob(os.path.join(directory, ext))
        )

    return sorted(files)


real_files = get_files(REAL_DIR)
fake_files = get_files(FAKE_DIR)

print(f"REAL recordings : {len(real_files)}")
print(f"FAKE recordings : {len(fake_files)}")


# ============================================================
# RECORDING LEVEL SPLIT
# ============================================================

random.shuffle(real_files)
random.shuffle(fake_files)

val_real_files = real_files[:VAL_REAL]
train_real_files = real_files[VAL_REAL:]

val_fake_files = fake_files[:VAL_FAKE]
train_fake_files = fake_files[VAL_FAKE:]


print("\n========================================")
print("RECORDING-LEVEL SPLIT")
print("========================================")

print(f"Train REAL : {len(train_real_files)}")
print(f"Train FAKE : {len(train_fake_files)}")
print(f"Val REAL   : {len(val_real_files)}")
print(f"Val FAKE   : {len(val_fake_files)}")


# ============================================================
# AUDIO LOADING
# ============================================================

def load_audio(path):

    waveform, sr = torchaudio.load(path)

    # Force mono -> [samples]
    if waveform.dim() == 2:
        waveform = waveform.mean(dim=0)

    elif waveform.dim() > 2:
        waveform = waveform.squeeze()

        if waveform.dim() > 1:
            waveform = waveform.mean(dim=0)

    waveform = waveform.contiguous()

    # Resample to 16 kHz
    if sr != TARGET_SR:
        waveform = torchaudio.functional.resample(
            waveform.unsqueeze(0),
            sr,
            TARGET_SR
        ).squeeze(0)

    # Peak normalization
    waveform = waveform / (
        waveform.abs().max() + 1e-8
    )

    return waveform.contiguous()


# ============================================================
# 2-SECOND CHUNKING
# ============================================================

def split_into_chunks(waveform):

    chunks = []

    length = waveform.shape[-1]

    for start in range(
        0,
        length,
        CHUNK_SAMPLES
    ):

        end = start + CHUNK_SAMPLES

        chunk = waveform[start:end]

        # Pad final chunk
        if chunk.shape[-1] < CHUNK_SAMPLES:

            padded = torch.zeros(
                CHUNK_SAMPLES,
                dtype=waveform.dtype
            )

            padded[:chunk.shape[-1]] = chunk

            chunk = padded

        chunks.append(chunk)

    return chunks


# ============================================================
# BUILD CHUNK DATASET
# ============================================================

def build_samples(files, label):

    samples = []

    for path in files:

        waveform = load_audio(path)

        chunks = split_into_chunks(waveform)

        print(
            f"{os.path.basename(path):20s} "
            f"duration={waveform.shape[-1] / TARGET_SR:.2f}s "
            f"chunks={len(chunks)}"
        )

        for chunk in chunks:

            samples.append(
                (
                    chunk,
                    label,
                    os.path.basename(path)
                )
            )

    return samples


print("\n========================================")
print("BUILDING TRAINING CHUNKS")
print("========================================")

train_samples = []

train_samples.extend(
    build_samples(
        train_real_files,
        0
    )
)

train_samples.extend(
    build_samples(
        train_fake_files,
        1
    )
)


print("\n========================================")
print("BUILDING VALIDATION CHUNKS")
print("========================================")

val_samples = []

val_samples.extend(
    build_samples(
        val_real_files,
        0
    )
)

val_samples.extend(
    build_samples(
        val_fake_files,
        1
    )
)


random.shuffle(train_samples)
random.shuffle(val_samples)


print("\n========================================")
print("CHUNK DATASET")
print("========================================")

print(f"Train chunks : {len(train_samples)}")
print(f"Val chunks   : {len(val_samples)}")


# ============================================================
# DATASET
# ============================================================

class ExternalChunkDataset(Dataset):

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        waveform, label, filename = self.samples[idx]

        return (
            waveform.unsqueeze(0),
            torch.tensor(
                label,
                dtype=torch.float32
            )
        )


train_dataset = ExternalChunkDataset(
    train_samples
)

val_dataset = ExternalChunkDataset(
    val_samples
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================================
# MODEL
# ============================================================

print("\n========================================")
print("E4 + GAN-2 EXTERNAL FINE-TUNING")
print("========================================")

print(f"Device        : {DEVICE}")
print(f"Base model    : {BASE_CHECKPOINT}")
print(f"Output model  : {OUTPUT_CHECKPOINT}")
print(f"Learning rate : {LR}")
print(f"Epochs        : {EPOCHS}")
print("========================================")


model = E4MultiScaleCNN().to(DEVICE)


checkpoint = torch.load(
    BASE_CHECKPOINT,
    map_location=DEVICE
)


if "model_state_dict" in checkpoint:

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

else:

    model.load_state_dict(checkpoint)


# ============================================================
# LOSS / OPTIMIZER
# ============================================================

criterion = torch.nn.BCEWithLogitsLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2
)


# ============================================================
# TRAINING
# ============================================================

best_f1 = -1.0


for epoch in range(
    1,
    EPOCHS + 1
):

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.train()

    train_loss = 0.0

    train_true = []
    train_pred = []

    for x, y in train_loader:

        x = x.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad()

        logits = model(x)

        loss = criterion(
            logits,
            y
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0
        )

        optimizer.step()

        train_loss += (
            loss.item() * x.size(0)
        )

        probs = torch.sigmoid(logits)

        preds = (
            probs >= 0.5
        ).long()

        train_true.extend(
            y.long()
            .detach()
            .cpu()
            .numpy()
        )

        train_pred.extend(
            preds
            .detach()
            .cpu()
            .numpy()
        )


    train_loss /= len(
        train_loader.dataset
    )

    train_acc = accuracy_score(
        train_true,
        train_pred
    )


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    model.eval()

    val_loss = 0.0

    val_true = []
    val_pred = []

    with torch.no_grad():

        for x, y in val_loader:

            x = x.to(DEVICE)
            y = y.to(DEVICE)

            logits = model(x)

            loss = criterion(
                logits,
                y
            )

            val_loss += (
                loss.item() * x.size(0)
            )

            probs = torch.sigmoid(logits)

            preds = (
                probs >= 0.5
            ).long()

            val_true.extend(
                y.long()
                .cpu()
                .numpy()
            )

            val_pred.extend(
                preds
                .cpu()
                .numpy()
            )


    val_loss /= len(
        val_loader.dataset
    )

    val_acc = accuracy_score(
        val_true,
        val_pred
    )

    val_precision = precision_score(
        val_true,
        val_pred,
        zero_division=0
    )

    val_recall = recall_score(
        val_true,
        val_pred,
        zero_division=0
    )

    val_f1 = f1_score(
        val_true,
        val_pred,
        zero_division=0
    )


    scheduler.step(val_f1)

    current_lr = optimizer.param_groups[0]["lr"]


    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train Loss {train_loss:.4f} | "
        f"Train Acc {train_acc:.4f} | "
        f"Val Loss {val_loss:.4f} | "
        f"Val Acc {val_acc:.4f} | "
        f"Precision {val_precision:.4f} | "
        f"Recall {val_recall:.4f} | "
        f"F1 {val_f1:.4f} | "
        f"LR {current_lr:.7f}"
    )


    # --------------------------------------------------------
    # SAVE BEST CHECKPOINT
    # --------------------------------------------------------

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
                    epoch
            },
            OUTPUT_CHECKPOINT
        )

        print(
            f"  -> BEST MODEL SAVED "
            f"(Val F1 = {val_f1:.4f})"
        )


# ============================================================
# COMPLETE
# ============================================================

print("\n========================================")
print("FINE-TUNING COMPLETE")
print("========================================")

print(
    f"Best Validation F1: {best_f1:.4f}"
)

print(
    f"Checkpoint: {OUTPUT_CHECKPOINT}"
)

print(
    "Original E4 + GAN-2 checkpoint "
    "was NOT modified."
)

print("========================================")