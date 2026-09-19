import os
import math
import copy
import random
import subprocess
from pathlib import Path

import torch
import torch.nn as nn
import torchaudio
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score

from e4_model import E4MultiScaleCNN


# ============================================================
# CONFIG
# ============================================================

TRAIN_DIR = Path(r"E:\AudioDeepfakeProject\external_final_split\train")
VAL_DIR = Path(r"E:\AudioDeepfakeProject\external_final_split\val")

START_CHECKPOINT = Path(
    r"E:\AudioDeepfakeProject\checkpoints\best_e4_gan_final.pt"
)

OUTPUT_CHECKPOINT = Path(
    r"E:\AudioDeepfakeProject\checkpoints\best_e4_gan_final_v2.pt"
)

SAMPLE_RATE = 16000
CHUNK_SECONDS = 2
CHUNK_SIZE = SAMPLE_RATE * CHUNK_SECONDS

BATCH_SIZE = 16
EPOCHS = 15

LEARNING_RATE = 1e-5
WEIGHT_DECAY = 1e-4

PATIENCE = 4
GRAD_CLIP = 1.0

NUM_WORKERS = 0

EXTENSIONS = {
    ".wav",
    ".mp3",
    ".ogg",
    ".flac",
    ".m4a",
}

SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 70)
print("E4 FINAL V2 FINE-TUNING")
print("=" * 70)

print(f"Device: {DEVICE}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

print(f"Starting checkpoint: {START_CHECKPOINT}")
print(f"Output checkpoint:   {OUTPUT_CHECKPOINT}")


# ============================================================
# AUDIO LOADING
# ============================================================

def load_audio(path):

    try:
        waveform, sr = torchaudio.load(str(path))

    except Exception as e:

        print(
            f"[FFMPEG FALLBACK] {path.name} | "
            f"torchaudio error: {str(e)[:80]}"
        )

        command = [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "pipe:1",
        ]

        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )

        audio = torch.frombuffer(
            result.stdout,
            dtype=torch.float32,
        ).clone()

        waveform = audio.unsqueeze(0)

        sr = SAMPLE_RATE

    # --------------------------------------------------------
    # MONO
    # --------------------------------------------------------

    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)

    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # --------------------------------------------------------
    # RESAMPLE
    # --------------------------------------------------------

    if sr != SAMPLE_RATE:

        waveform = torchaudio.functional.resample(
            waveform,
            sr,
            SAMPLE_RATE,
        )

    # --------------------------------------------------------
    # WHOLE-RECORDING PEAK NORMALIZATION
    # --------------------------------------------------------

    peak = waveform.abs().max()

    if peak > 0:
        waveform = waveform / peak

    return waveform


# ============================================================
# CHUNKING
# ============================================================

def make_chunks(waveform):

    total_samples = waveform.shape[-1]

    chunks = []

    if total_samples <= 0:
        return chunks

    for start in range(
        0,
        total_samples,
        CHUNK_SIZE,
    ):

        chunk = waveform[
            :,
            start:start + CHUNK_SIZE
        ]

        # ----------------------------------------------------
        # PAD LAST CHUNK
        # ----------------------------------------------------

        if chunk.shape[-1] < CHUNK_SIZE:

            padding = CHUNK_SIZE - chunk.shape[-1]

            chunk = torch.nn.functional.pad(
                chunk,
                (0, padding),
            )

        chunks.append(chunk)

    return chunks


# ============================================================
# DATASET
# ============================================================

class AudioChunkDataset(Dataset):

    def __init__(self, root):

        self.samples = []

        root = Path(root)

        for label_name, label in [
            ("real", 0.0),
            ("fake", 1.0),
        ]:

            folder = root / label_name

            if not folder.exists():
                raise FileNotFoundError(
                    f"Missing folder: {folder}"
                )

            files = sorted(
                [
                    p
                    for p in folder.iterdir()
                    if p.is_file()
                    and p.suffix.lower() in EXTENSIONS
                ]
            )

            for path in files:

                try:

                    waveform = load_audio(path)

                    chunks = make_chunks(waveform)

                    for chunk in chunks:

                        self.samples.append(
                            (
                                chunk,
                                torch.tensor(
                                    label,
                                    dtype=torch.float32,
                                ),
                                path.name,
                            )
                        )

                except Exception as e:

                    print(
                        f"[SKIP] {path.name}: {e}"
                    )

        print(
            f"{root.name}: "
            f"{len(self.samples)} chunks"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        waveform, label, name = self.samples[index]

        return waveform, label


# ============================================================
# CREATE DATASETS
# ============================================================

print("\nLoading training data...")

train_dataset = AudioChunkDataset(TRAIN_DIR)

print("Loading validation data...")

val_dataset = AudioChunkDataset(VAL_DIR)


# ============================================================
# DATA LOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
)


# ============================================================
# DATASET SUMMARY
# ============================================================

def count_recordings(folder):

    real = len(
        [
            p
            for p in (folder / "real").iterdir()
            if p.suffix.lower() in EXTENSIONS
        ]
    )

    fake = len(
        [
            p
            for p in (folder / "fake").iterdir()
            if p.suffix.lower() in EXTENSIONS
        ]
    )

    return real, fake


train_real, train_fake = count_recordings(TRAIN_DIR)
val_real, val_fake = count_recordings(VAL_DIR)

print("\n" + "=" * 70)
print("DATASET SUMMARY")
print("=" * 70)

print(
    f"Train recordings : "
    f"{train_real} REAL + {train_fake} FAKE = "
    f"{train_real + train_fake}"
)

print(
    f"Train chunks     : "
    f"{len(train_dataset)}"
)

print(
    f"Val recordings   : "
    f"{val_real} REAL + {val_fake} FAKE = "
    f"{val_real + val_fake}"
)

print(
    f"Val chunks       : "
    f"{len(val_dataset)}"
)


# ============================================================
# MODEL
# ============================================================

print("\nLoading E4 model...")

model = E4MultiScaleCNN()

checkpoint = torch.load(
    START_CHECKPOINT,
    map_location=DEVICE,
)

# ------------------------------------------------------------
# SUPPORT BOTH:
# 1. plain state_dict
# 2. checkpoint dictionary
# ------------------------------------------------------------

if isinstance(checkpoint, dict):

    if "model_state_dict" in checkpoint:

        state_dict = checkpoint["model_state_dict"]

    elif "state_dict" in checkpoint:

        state_dict = checkpoint["state_dict"]

    else:

        state_dict = checkpoint

else:

    state_dict = checkpoint


# Remove possible "module." prefix
clean_state_dict = {}

for key, value in state_dict.items():

    if key.startswith("module."):
        key = key[7:]

    clean_state_dict[key] = value


model.load_state_dict(
    clean_state_dict,
    strict=True,
)

model = model.to(DEVICE)


# ============================================================
# MODEL INFORMATION
# ============================================================

total_params = sum(
    p.numel()
    for p in model.parameters()
)

trainable_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("\nMODEL INFORMATION")
print(
    f"Total parameters     : {total_params:,}"
)

print(
    f"Trainable parameters : {trainable_params:,}"
)


# ============================================================
# LOSS / OPTIMIZER
# ============================================================

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=1,
)


# ============================================================
# VALIDATION
# ============================================================

def validate():

    model.eval()

    all_labels = []
    all_predictions = []

    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():

        for waveforms, labels in val_loader:

            waveforms = waveforms.to(
                DEVICE,
                non_blocking=True,
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True,
            )

            logits = model(waveforms)

            loss = criterion(
                logits,
                labels,
            )

            probabilities = torch.sigmoid(
                logits
            )

            predictions = (
                probabilities >= 0.5
            ).float()

            total_loss += (
                loss.item()
                * labels.size(0)
            )

            total_samples += labels.size(0)

            all_labels.extend(
                labels.cpu().numpy().tolist()
            )

            all_predictions.extend(
                predictions.cpu().numpy().tolist()
            )

    avg_loss = (
        total_loss / total_samples
    )

    accuracy = accuracy_score(
        all_labels,
        all_predictions,
    )

    precision = precision_score(
        all_labels,
        all_predictions,
        zero_division=0,
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        zero_division=0,
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        zero_division=0,
    )

    return (
        avg_loss,
        accuracy,
        precision,
        recall,
        f1,
    )


# ============================================================
# TRAINING
# ============================================================

best_f1 = -1.0
best_epoch = 0
patience_counter = 0

print("\n" + "=" * 70)
print("TRAINING")
print("=" * 70)

for epoch in range(
    1,
    EPOCHS + 1,
):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for waveforms, labels in train_loader:

        waveforms = waveforms.to(
            DEVICE,
            non_blocking=True,
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(waveforms)

        loss = criterion(
            logits,
            labels,
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRAD_CLIP,
        )

        optimizer.step()

        running_loss += (
            loss.item()
            * labels.size(0)
        )

        probabilities = torch.sigmoid(
            logits
        )

        predictions = (
            probabilities >= 0.5
        ).float()

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    train_loss = (
        running_loss / total
    )

    train_acc = (
        correct / total
    )

    (
        val_loss,
        val_acc,
        val_precision,
        val_recall,
        val_f1,
    ) = validate()

    scheduler.step(val_f1)

    current_lr = optimizer.param_groups[0]["lr"]

    print(
        f"\nEpoch {epoch:02d}/{EPOCHS} | "
        f"Train Loss {train_loss:.4f} | "
        f"Train Acc {train_acc:.4f} | "
        f"Val Loss {val_loss:.4f} | "
        f"Val Acc {val_acc:.4f} | "
        f"Val Precision {val_precision:.4f} | "
        f"Val Recall {val_recall:.4f} | "
        f"Val F1 {val_f1:.4f} | "
        f"LR {current_lr:.2e}"
    )

    # --------------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------------

    if val_f1 > best_f1:

        best_f1 = val_f1
        best_epoch = epoch
        patience_counter = 0

        torch.save(
            {
                "model_state_dict": copy.deepcopy(
                    model.state_dict()
                ),
                "epoch": epoch,
                "val_f1": val_f1,
                "val_accuracy": val_acc,
                "val_precision": val_precision,
                "val_recall": val_recall,
                "learning_rate": current_lr,
            },
            OUTPUT_CHECKPOINT,
        )

        print(
            f"  >>> BEST MODEL SAVED "
            f"(Val F1 = {val_f1:.4f})"
        )

    else:

        patience_counter += 1

        print(
            f"  No improvement "
            f"({patience_counter}/{PATIENCE})"
        )

    # --------------------------------------------------------
    # EARLY STOPPING
    # --------------------------------------------------------

    if patience_counter >= PATIENCE:

        print(
            "\nEarly stopping triggered."
        )

        break


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINE-TUNING COMPLETE")
print("=" * 70)

print(
    f"Best epoch : {best_epoch}"
)

print(
    f"Best Val F1: {best_f1:.4f}"
)

print(
    f"Checkpoint : {OUTPUT_CHECKPOINT}"
)

print("=" * 70)