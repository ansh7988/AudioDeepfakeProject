import os
import random
import numpy as np
import torch
import torchaudio

from torch.utils.data import Dataset, DataLoader
from torch import nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from e4_model import E4MultiScaleCNN


# ============================================================
# CONFIG
# ============================================================

BASE_DIR = r"E:\AudioDeepfakeProject"

TRAIN_DIR = os.path.join(BASE_DIR, "external_unseen_split", "train")
VAL_DIR   = os.path.join(BASE_DIR, "external_unseen_split", "val")

OLD_CHECKPOINT = os.path.join(
    BASE_DIR,
    "checkpoints",
    "best_e4_gan_external.pt"
)

NEW_CHECKPOINT = os.path.join(
    BASE_DIR,
    "checkpoints",
    "best_e4_gan_unseen.pt"
)

SAMPLE_RATE = 16000
CHUNK_SECONDS = 2
NUM_SAMPLES = SAMPLE_RATE * CHUNK_SECONDS

BATCH_SIZE = 16
EPOCHS = 15
LR = 1e-5
WEIGHT_DECAY = 1e-4

SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 65)
print("E4 + GAN-2 + OLD EXTERNAL + NEW UNSEEN FINE-TUNING")
print("=" * 65)

print("Device        :", DEVICE)
print("Old checkpoint:", OLD_CHECKPOINT)
print("New checkpoint:", NEW_CHECKPOINT)


# ============================================================
# AUDIO LOADING
# ============================================================

def load_audio(path):

    waveform, sr = torchaudio.load(path)

    # Mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample
    if sr != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(
            waveform,
            sr,
            SAMPLE_RATE
        )

    waveform = waveform.squeeze(0)

    # Peak normalization
    peak = waveform.abs().max()

    if peak > 0:
        waveform = waveform / peak

    return waveform


# ============================================================
# CHUNKING
# ============================================================

def make_chunks(waveform):

    chunks = []

    length = waveform.shape[0]

    if length < NUM_SAMPLES:

        padded = torch.zeros(NUM_SAMPLES)

        padded[:length] = waveform

        chunks.append(padded)

    else:

        for start in range(
            0,
            length,
            NUM_SAMPLES
        ):

            chunk = waveform[start:start + NUM_SAMPLES]

            if chunk.shape[0] < NUM_SAMPLES:

                padded = torch.zeros(NUM_SAMPLES)

                padded[:chunk.shape[0]] = chunk

                chunk = padded

            chunks.append(chunk)

    return chunks


# ============================================================
# DATASET
# ============================================================

class ExternalDataset(Dataset):

    def __init__(self, root):

        self.samples = []

        extensions = (
            ".wav",
            ".ogg",
            ".mp3",
            ".flac"
        )

        for label_name, label in [
            ("real", 0),
            ("fake", 1)
        ]:

            folder = os.path.join(
                root,
                label_name
            )

            for filename in sorted(os.listdir(folder)):

                if not filename.lower().endswith(extensions):
                    continue

                path = os.path.join(
                    folder,
                    filename
                )

                waveform = load_audio(path)

                chunks = make_chunks(waveform)

                for chunk_idx, chunk in enumerate(chunks):

                    self.samples.append(
                        (
                            chunk,
                            label,
                            filename,
                            chunk_idx
                        )
                    )

        print(
            f"{os.path.basename(root).upper():5s} "
            f"chunks: {len(self.samples)}"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        waveform, label, filename, chunk_idx = self.samples[index]

        waveform = waveform.reshape(
            1,
            NUM_SAMPLES
        )

        return (
            waveform.float(),
            torch.tensor(label).float()
        )


# ============================================================
# DATA
# ============================================================

train_dataset = ExternalDataset(TRAIN_DIR)
val_dataset   = ExternalDataset(VAL_DIR)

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


# ============================================================
# MODEL
# ============================================================

model = E4MultiScaleCNN().to(DEVICE)

checkpoint = torch.load(
    OLD_CHECKPOINT,
    map_location=DEVICE
)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

else:

    model.load_state_dict(checkpoint)


print("\nModel loaded successfully.")


# ============================================================
# TRAINING
# ============================================================

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3
)


best_f1 = -1.0


for epoch in range(1, EPOCHS + 1):

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.train()

    train_preds = []
    train_targets = []

    train_loss = 0.0

    for x, y in train_loader:

        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)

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

        train_loss += loss.item() * x.size(0)

        probs = torch.sigmoid(logits)

        preds = (
            probs >= 0.5
        ).long()

        train_preds.extend(
            preds.detach().cpu().numpy()
        )

        train_targets.extend(
            y.detach().cpu().numpy()
        )

    train_loss /= len(train_dataset)

    train_acc = accuracy_score(
        train_targets,
        train_preds
    )


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    model.eval()

    val_preds = []
    val_targets = []

    val_probs = []

    with torch.no_grad():

        for x, y in val_loader:

            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)

            logits = model(x)

            probs = torch.sigmoid(logits)

            preds = (
                probs >= 0.5
            ).long()

            val_probs.extend(
                probs.cpu().numpy()
            )

            val_preds.extend(
                preds.cpu().numpy()
            )

            val_targets.extend(
                y.cpu().numpy()
            )


    val_acc = accuracy_score(
        val_targets,
        val_preds
    )

    val_precision = precision_score(
        val_targets,
        val_preds,
        zero_division=0
    )

    val_recall = recall_score(
        val_targets,
        val_preds,
        zero_division=0
    )

    val_f1 = f1_score(
        val_targets,
        val_preds,
        zero_division=0
    )


    scheduler.step(val_f1)


    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train Loss {train_loss:.4f} | "
        f"Train Acc {train_acc:.4f} | "
        f"Val Acc {val_acc:.4f} | "
        f"Val Precision {val_precision:.4f} | "
        f"Val Recall {val_recall:.4f} | "
        f"Val F1 {val_f1:.4f} | "
        f"LR {optimizer.param_groups[0]['lr']:.2e}"
    )


    # --------------------------------------------------------
    # SAVE BEST
    # --------------------------------------------------------

    if val_f1 > best_f1:

        best_f1 = val_f1

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "best_val_f1": best_f1,
                "epoch": epoch
            },
            NEW_CHECKPOINT
        )

        print(
            f"  >>> BEST MODEL SAVED "
            f"(Val F1 = {best_f1:.4f})"
        )


print("\n" + "=" * 65)
print("FINE-TUNING COMPLETE")
print("=" * 65)

print("Best Validation F1:", f"{best_f1:.4f}")
print("Checkpoint:", NEW_CHECKPOINT)

print("\nIMPORTANT:")
print("external_unseen_split/test was NOT used.")
print("Final test remains completely untouched.")