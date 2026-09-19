import os
import torch
import torchaudio
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from e4_model import E4MultiScaleCNN


# ============================================================
# CONFIG
# ============================================================

BASE_DIR = r"E:\AudioDeepfakeProject"

TEST_DIR = os.path.join(
    BASE_DIR,
    "external_unseen_split",
    "test"
)

CHECKPOINT = os.path.join(
    BASE_DIR,
    "checkpoints",
    "best_e4_gan_unseen.pt"
)

SAMPLE_RATE = 16000
NUM_SAMPLES = 32000

THRESHOLD = 0.5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# AUDIO
# ============================================================

def load_audio(path):

    waveform, sr = torchaudio.load(path)

    # Mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(
            dim=0,
            keepdim=True
        )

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

    for start in range(
        0,
        length,
        NUM_SAMPLES
    ):

        chunk = waveform[
            start:start + NUM_SAMPLES
        ]

        if chunk.shape[0] < NUM_SAMPLES:

            padded = torch.zeros(
                NUM_SAMPLES
            )

            padded[:chunk.shape[0]] = chunk

            chunk = padded

        chunks.append(chunk)

    return chunks


# ============================================================
# MODEL
# ============================================================

print("=" * 65)
print("FINAL UNSEEN TEST EVALUATION")
print("=" * 65)

print("Device     :", DEVICE)
print("Checkpoint :", CHECKPOINT)
print("Test Dir   :", TEST_DIR)
print("Threshold  :", THRESHOLD)

model = E4MultiScaleCNN().to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE
)

if (
    isinstance(checkpoint, dict)
    and "model_state_dict" in checkpoint
):

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

else:

    model.load_state_dict(checkpoint)

model.eval()

print("\nModel loaded successfully.")


# ============================================================
# RECORDING EVALUATION
# ============================================================

results = []

all_targets = []
all_probs = []


for label_name, label in [
    ("real", 0),
    ("fake", 1)
]:

    folder = os.path.join(
        TEST_DIR,
        label_name
    )

    files = sorted([
        f for f in os.listdir(folder)
        if f.lower().endswith(
            (".wav", ".ogg", ".mp3", ".flac")
        )
    ])

    for filename in files:

        path = os.path.join(
            folder,
            filename
        )

        waveform = load_audio(path)

        chunks = make_chunks(waveform)

        chunk_probs = []

        with torch.no_grad():

            for chunk in chunks:

                x = chunk.reshape(
                    1,
                    1,
                    NUM_SAMPLES
                ).to(DEVICE)

                logits = model(x)

                prob = torch.sigmoid(
                    logits
                ).item()

                chunk_probs.append(prob)

        # Recording-level aggregation
        recording_prob = float(
            np.mean(chunk_probs)
        )

        prediction = (
            1
            if recording_prob >= THRESHOLD
            else 0
        )

        correct = (
            prediction == label
        )

        all_targets.append(label)
        all_probs.append(recording_prob)

        results.append({
            "filename": filename,
            "actual": label_name.upper(),
            "prediction": (
                "FAKE"
                if prediction == 1
                else "REAL"
            ),
            "prob_fake": recording_prob,
            "chunks": len(chunks),
            "correct": correct
        })

        print(
            f"{filename:35s} | "
            f"Actual: {label_name.upper():4s} | "
            f"Pred: "
            f"{'FAKE' if prediction else 'REAL':4s} | "
            f"P(fake): {recording_prob:.4f} | "
            f"Chunks: {len(chunks):2d} | "
            f"{'PASS' if correct else 'FAIL'}"
        )


# ============================================================
# METRICS
# ============================================================

predictions = [
    1 if p >= THRESHOLD else 0
    for p in all_probs
]

accuracy = accuracy_score(
    all_targets,
    predictions
)

precision = precision_score(
    all_targets,
    predictions,
    zero_division=0
)

recall = recall_score(
    all_targets,
    predictions,
    zero_division=0
)

f1 = f1_score(
    all_targets,
    predictions,
    zero_division=0
)

auc = roc_auc_score(
    all_targets,
    all_probs
)

cm = confusion_matrix(
    all_targets,
    predictions
)


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n")
print("=" * 65)
print("FINAL UNSEEN TEST RESULTS")
print("=" * 65)

print(f"Test Samples : {len(all_targets)}")
print(f"Threshold    : {THRESHOLD:.2f}")

print(f"\nAccuracy     : {accuracy:.4f}")
print(f"Precision    : {precision:.4f}")
print(f"Recall       : {recall:.4f}")
print(f"F1 Score     : {f1:.4f}")
print(f"ROC-AUC      : {auc:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\n" + "=" * 65)
print("INTERPRETATION")
print("=" * 65)

tn, fp, fn, tp = cm.ravel()

print(f"REAL correct : {tn}")
print(f"REAL → FAKE  : {fp}")
print(f"FAKE correct : {tp}")
print(f"FAKE → REAL  : {fn}")

print("\nTest set was NEVER used during training.")
print("No weights were updated using these recordings.")
print("=" * 65)