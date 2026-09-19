import os
import random
import numpy as np
import pandas as pd
import torch
import torchaudio
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from e4_model import E4MultiScaleCNN


# ============================================================
# CONFIG
# ============================================================

TRAIN_CSV = r"E:\AudioDeepfakeProject\results\train.csv"
VAL_CSV = r"E:\AudioDeepfakeProject\results\val.csv"

CHECKPOINT_PATH = (
    r"E:\AudioDeepfakeProject\checkpoints\best_e4_domain.pt"
)

TARGET_SR = 16000
NUM_SAMPLES = 32000

BATCH_SIZE = 32
EPOCHS = 12
LR = 5e-4
WEIGHT_DECAY = 1e-4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# DATASET
# ============================================================

class DomainRobustWaveFakeDataset(Dataset):

    def __init__(self, csv_path, augment=False):

        self.df = pd.read_csv(csv_path)
        self.augment = augment

        print(
            f"Loaded {len(self.df)} samples from "
            f"{os.path.basename(csv_path)}"
        )

    def __len__(self):
        return len(self.df)

    def normalize(self, waveform):

        peak = waveform.abs().max()

        waveform = waveform / (peak + 1e-8)

        return waveform

    def fix_length(self, waveform):

        length = waveform.shape[-1]

        if length > NUM_SAMPLES:

            # Random crop during training
            if self.augment:
                start = random.randint(
                    0,
                    length - NUM_SAMPLES
                )
            else:
                start = (
                    length - NUM_SAMPLES
                ) // 2

            waveform = waveform[
                :,
                start:start + NUM_SAMPLES
            ]

        elif length < NUM_SAMPLES:

            pad_length = (
                NUM_SAMPLES - length
            )

            waveform = torch.nn.functional.pad(
                waveform,
                (0, pad_length)
            )

        return waveform

    # --------------------------------------------------------
    # DOMAIN AUGMENTATIONS
    # --------------------------------------------------------

    def random_gain(self, waveform):

        # Simulates different recording volume
        gain_db = random.uniform(-8.0, 8.0)

        gain = 10 ** (gain_db / 20.0)

        return waveform * gain

    def random_noise(self, waveform):

        # Add mild background/environment noise
        noise_level = random.uniform(
            0.001,
            0.015
        )

        noise = torch.randn_like(waveform)

        return waveform + noise * noise_level

    def random_resample(self, waveform):

        # Simulate different audio pipelines
        choices = [
            8000,
            12000,
            16000,
            24000
        ]

        intermediate_sr = random.choice(
            choices
        )

        if intermediate_sr == TARGET_SR:
            return waveform

        waveform = torchaudio.functional.resample(
            waveform,
            TARGET_SR,
            intermediate_sr
        )

        waveform = torchaudio.functional.resample(
            waveform,
            intermediate_sr,
            TARGET_SR
        )

        return waveform

    def random_filter(self, waveform):

        choice = random.random()

        # Low-pass: microphone / codec-like bandwidth
        if choice < 0.35:

            cutoff = random.choice([
                3000,
                4000,
                6000,
                8000
            ])

            waveform = torchaudio.functional.lowpass_biquad(
                waveform,
                TARGET_SR,
                cutoff
            )

        # High-pass: remove low-frequency rumble
        elif choice < 0.60:

            cutoff = random.choice([
                60,
                80,
                120,
                180
            ])

            waveform = torchaudio.functional.highpass_biquad(
                waveform,
                TARGET_SR,
                cutoff
            )

        return waveform

    def random_echo(self, waveform):

        # Mild room / device echo
        if random.random() < 0.30:

            delay_ms = random.uniform(
                30,
                120
            )

            delay = int(
                TARGET_SR *
                delay_ms /
                1000.0
            )

            if delay < waveform.shape[-1]:

                echo = torch.zeros_like(
                    waveform
                )

                echo[
                    :,
                    delay:
                ] = waveform[
                    :,
                    :-delay
                ] * random.uniform(
                    0.05,
                    0.20
                )

                waveform = waveform + echo

        return waveform

    def random_quantization(self, waveform):

        # Mild compression/quantization-like effect
        if random.random() < 0.25:

            levels = random.choice([
                128,
                256,
                512,
                1024
            ])

            waveform = (
                torch.round(
                    waveform * levels
                ) / levels
            )

        return waveform

    def augment_audio(self, waveform):

        # Random order of realistic domain changes

        if random.random() < 0.70:
            waveform = self.random_gain(
                waveform
            )

        if random.random() < 0.50:
            waveform = self.random_noise(
                waveform
            )

        if random.random() < 0.50:
            waveform = self.random_resample(
                waveform
            )

        if random.random() < 0.50:
            waveform = self.random_filter(
                waveform
            )

        if random.random() < 0.30:
            waveform = self.random_echo(
                waveform
            )

        if random.random() < 0.25:
            waveform = self.random_quantization(
                waveform
            )

        # Prevent extreme amplitude
        waveform = torch.clamp(
            waveform,
            -1.0,
            1.0
        )

        return waveform

    def __getitem__(self, index):

        row = self.df.iloc[index]

        path = str(row["filepath"])
        label = float(row["label"])

        waveform, sr = torchaudio.load(path)

        # Stereo -> mono
        if waveform.shape[0] > 1:

            waveform = waveform.mean(
                dim=0,
                keepdim=True
            )

        # Resample
        if sr != TARGET_SR:

            waveform = torchaudio.functional.resample(
                waveform,
                sr,
                TARGET_SR
            )

        # Fixed 2-second input
        waveform = self.fix_length(
            waveform
        )

        # Apply augmentation ONLY to training
        if self.augment:

            waveform = self.augment_audio(
                waveform
            )

        # Same basic normalization
        waveform = self.normalize(
            waveform
        )

        return (
            waveform.float(),
            torch.tensor(
                label,
                dtype=torch.float32
            )
        )


# ============================================================
# LOAD DATA
# ============================================================

train_dataset = DomainRobustWaveFakeDataset(
    TRAIN_CSV,
    augment=True
)

val_dataset = DomainRobustWaveFakeDataset(
    VAL_CSV,
    augment=False
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)


# ============================================================
# MODEL
# ============================================================

model = E4MultiScaleCNN().to(DEVICE)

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
    patience=2
)


# ============================================================
# TRAINING
# ============================================================

best_val_f1 = -1.0

print("\n========================================")
print("E4 DOMAIN-ROBUST TRAINING")
print("========================================")
print(f"Device      : {DEVICE}")
print(f"Train       : {len(train_dataset)}")
print(f"Validation  : {len(val_dataset)}")
print(f"Epochs      : {EPOCHS}")
print(f"Batch size  : {BATCH_SIZE}")
print(f"Learning rate: {LR}")
print("External dataset is NOT used.")
print("========================================\n")


for epoch in range(1, EPOCHS + 1):

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.train()

    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for waveforms, labels in train_loader:

        waveforms = waveforms.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad()

        logits = model(
            waveforms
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
            loss.item() *
            labels.size(0)
        )

        predictions = (
            torch.sigmoid(logits) >= 0.5
        ).float()

        train_correct += (
            predictions == labels
        ).sum().item()

        train_total += labels.size(0)

    train_loss /= train_total

    train_accuracy = (
        train_correct /
        train_total
    )


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    model.eval()

    val_loss = 0.0

    val_probs = []
    val_labels = []

    with torch.no_grad():

        for waveforms, labels in val_loader:

            waveforms = waveforms.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            logits = model(
                waveforms
            )

            loss = criterion(
                logits,
                labels
            )

            val_loss += (
                loss.item() *
                labels.size(0)
            )

            probs = torch.sigmoid(
                logits
            )

            val_probs.extend(
                probs.cpu().numpy()
            )

            val_labels.extend(
                labels.cpu().numpy()
            )

    val_loss /= len(
        val_dataset
    )

    val_probs = np.array(
        val_probs
    )

    val_labels = np.array(
        val_labels
    )

    val_preds = (
        val_probs >= 0.5
    ).astype(int)

    val_accuracy = accuracy_score(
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
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train Loss {train_loss:.4f} | "
        f"Train Acc {train_accuracy:.4f} | "
        f"Val Loss {val_loss:.4f} | "
        f"Val Acc {val_accuracy:.4f} | "
        f"Precision {val_precision:.4f} | "
        f"Recall {val_recall:.4f} | "
        f"F1 {val_f1:.4f} | "
        f"LR {current_lr:.6f}"
    )


    # --------------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------------

    if val_f1 > best_val_f1:

        best_val_f1 = val_f1

        torch.save(
            {
                "model_state_dict":
                    model.state_dict(),

                "val_f1":
                    val_f1,

                "val_accuracy":
                    val_accuracy,

                "epoch":
                    epoch
            },
            CHECKPOINT_PATH
        )

        print(
            f"  -> BEST MODEL SAVED "
            f"(Val F1 = {val_f1:.4f})"
        )


# ============================================================
# FINISHED
# ============================================================

print("\n========================================")
print("TRAINING COMPLETE")
print("========================================")
print(
    f"Best Validation F1: "
    f"{best_val_f1:.4f}"
)
print(
    f"Checkpoint: "
    f"{CHECKPOINT_PATH}"
)
print("Original E4 checkpoint was NOT modified.")
print("========================================")