import os
import torch
import torchaudio
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from e4_model import E4MultiScaleCNN


# =========================
# PATHS
# =========================
REAL_DIR = r"E:\AudioDeepfakeProject\external_dataset\real"
FAKE_DIR = r"E:\AudioDeepfakeProject\external_dataset\fake"

CHECKPOINT = r"E:\AudioDeepfakeProject\checkpoints\best_e4.pt"

TARGET_SR = 16000
CHUNK_SAMPLES = 32000

# E4 threshold from previous evaluation
THRESHOLD = 0.44

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =========================
# LOAD MODEL
# =========================
model = E4MultiScaleCNN().to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE
)

# E4 checkpoint contains:
# model_state_dict, val_f1, val_accuracy, epoch
model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print(f"Device: {DEVICE}")
print("E4 model loaded successfully.")


# =========================
# AUDIO PREPROCESSING
# =========================
def load_audio(path):

    waveform, sr = torchaudio.load(path)

    # Stereo -> mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(
            dim=0,
            keepdim=True
        )

    # Resample to E4 training sample rate
    if sr != TARGET_SR:
        waveform = torchaudio.functional.resample(
            waveform,
            sr,
            TARGET_SR
        )

    waveform = waveform.squeeze(0)

    # Same per-audio peak normalization
    # used by E4 training preprocessing
    waveform = waveform / (
        waveform.abs().max() + 1e-8
    )

    return waveform


# =========================
# CREATE 2-SECOND CHUNKS
# =========================
def make_chunks(waveform):

    chunks = []

    # Audio shorter than 2 seconds
    if len(waveform) < CHUNK_SAMPLES:

        padded = torch.zeros(
            CHUNK_SAMPLES
        )

        padded[:len(waveform)] = waveform

        chunks.append(padded)

    else:

        for start in range(
            0,
            len(waveform),
            CHUNK_SAMPLES
        ):

            chunk = waveform[
                start:start + CHUNK_SAMPLES
            ]

            # Last incomplete chunk
            if len(chunk) < CHUNK_SAMPLES:

                padded = torch.zeros(
                    CHUNK_SAMPLES
                )

                padded[:len(chunk)] = chunk

                chunk = padded

            chunks.append(chunk)

    return chunks


# =========================
# PREDICT ONE RECORDING
# =========================
def predict_file(path):

    waveform = load_audio(path)

    chunks = make_chunks(waveform)

    probabilities = []

    with torch.no_grad():

        for chunk in chunks:

            # [32000]
            # ->
            # [1, 1, 32000]

            x = (
                chunk
                .unsqueeze(0)
                .unsqueeze(0)
                .to(DEVICE)
            )

            logits = model(x)

            probability = torch.sigmoid(
                logits
            ).item()

            probabilities.append(
                probability
            )

    # Combine all 2-second chunks
    # into one recording-level score
    final_probability = float(
        np.mean(probabilities)
    )

    prediction = (
        1
        if final_probability >= THRESHOLD
        else 0
    )

    return (
        final_probability,
        prediction,
        len(chunks)
    )


# =========================
# EVALUATION
# =========================
y_true = []
y_pred = []

results = []


def process_directory(directory, label):

    files = sorted([
        f
        for f in os.listdir(directory)
        if f.lower().endswith(
            (
                ".wav",
                ".mp3",
                ".ogg",
                ".flac",
                ".m4a"
            )
        )
    ])

    for filename in files:

        path = os.path.join(
            directory,
            filename
        )

        probability, prediction, chunks = (
            predict_file(path)
        )

        y_true.append(label)
        y_pred.append(prediction)

        results.append(
            {
                "filename": filename,
                "actual": label,
                "probability": probability,
                "prediction": prediction,
                "chunks": chunks
            }
        )

        print(
            f"{filename:40s} "
            f"Actual={label} "
            f"Prob={probability:.4f} "
            f"Pred={prediction} "
            f"Chunks={chunks}"
        )


# =========================
# REAL
# =========================
print("\nProcessing REAL files...")

process_directory(
    REAL_DIR,
    0
)


# =========================
# FAKE
# =========================
print("\nProcessing FAKE files...")

process_directory(
    FAKE_DIR,
    1
)


# =========================
# METRICS
# =========================
accuracy = accuracy_score(
    y_true,
    y_pred
)

precision = precision_score(
    y_true,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    zero_division=0
)

cm = confusion_matrix(
    y_true,
    y_pred
)


# =========================
# RESULTS
# =========================
print("\n==============================")
print("EXTERNAL EVALUATION — E4")
print("==============================")

print(f"Samples    : {len(y_true)}")
print(f"Threshold  : {THRESHOLD:.2f}")
print(f"Accuracy   : {accuracy:.4f}")
print(f"Precision  : {precision:.4f}")
print(f"Recall     : {recall:.4f}")
print(f"F1 Score   : {f1:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nInterpretation:")
print("0 = REAL")
print("1 = FAKE")