import os
import numpy as np
import torch
import torchaudio

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)

from e4_model import E4MultiScaleCNN


# ============================================================
# CONFIG
# ============================================================

BASE_DIR = r"E:\AudioDeepfakeProject"

VAL_DIR = os.path.join(
    BASE_DIR,
    "external_final_split",
    "val"
)

CHECKPOINT = r"E:\AudioDeepfakeProject\checkpoints\best_e4_gan_final_v2.pt"

SAMPLE_RATE = 16000
CHUNK_SECONDS = 2
NUM_SAMPLES = SAMPLE_RATE * CHUNK_SECONDS

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# AUDIO LOADING
# ============================================================

def load_audio(path):

    try:

        waveform, sr = torchaudio.load(path)

    except Exception:

        import subprocess
        import io

        result = subprocess.run(
            [
                "ffmpeg",
                "-v", "error",
                "-i", path,
                "-f", "wav",
                "-ac", "1",
                "-ar", str(SAMPLE_RATE),
                "pipe:1"
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True
        )

        waveform, sr = torchaudio.load(
            io.BytesIO(result.stdout),
            format="wav"
        )

    if waveform.shape[0] > 1:

        waveform = waveform.mean(
            dim=0,
            keepdim=True
        )

    if sr != SAMPLE_RATE:

        waveform = torchaudio.functional.resample(
            waveform,
            sr,
            SAMPLE_RATE
        )

    waveform = waveform.squeeze(0)

    # IMPORTANT:
    # normalize WHOLE recording before chunking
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

        padded = torch.zeros(
            NUM_SAMPLES
        )

        padded[:length] = waveform

        chunks.append(padded)

    else:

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
# RECORDING PREDICTION
# ============================================================

def predict_recording(
    model,
    path
):

    waveform = load_audio(path)

    chunks = make_chunks(
        waveform
    )

    probabilities = []

    model.eval()

    with torch.no_grad():

        for chunk in chunks:

            x = chunk.reshape(
                1,
                1,
                NUM_SAMPLES
            ).to(DEVICE)

            logits = model(x)

            probability = torch.sigmoid(
                logits
            ).item()

            probabilities.append(
                probability
            )

    # Recording-level aggregation
    mean_probability = float(
        np.mean(probabilities)
    )

    max_probability = float(
        np.max(probabilities)
    )

    return (
        mean_probability,
        max_probability,
        probabilities
    )


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 70)
print("FINAL VALIDATION THRESHOLD ANALYSIS")
print("=" * 70)

print("Device:", DEVICE)
print("Checkpoint:", CHECKPOINT)

model = E4MultiScaleCNN().to(
    DEVICE
)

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

    model.load_state_dict(
        checkpoint
    )

model.eval()

print("Model loaded successfully.")


# ============================================================
# COLLECT VALIDATION RECORDINGS
# ============================================================

records = []

for label_name, label in [
    ("real", 0),
    ("fake", 1)
]:

    folder = os.path.join(
        VAL_DIR,
        label_name
    )

    for filename in sorted(
        os.listdir(folder)
    ):

        if not filename.lower().endswith(
            (
                ".wav",
                ".ogg",
                ".mp3",
                ".flac",
                ".m4a"
            )
        ):
            continue

        path = os.path.join(
            folder,
            filename
        )

        mean_p, max_p, chunk_probs = predict_recording(
            model,
            path
        )

        records.append(
            {
                "filename": filename,
                "label": label,
                "mean": mean_p,
                "max": max_p,
                "chunks": len(chunk_probs)
            }
        )

        print(
            f"{label_name.upper():4s} "
            f"{filename:20s} "
            f"Mean={mean_p:.4f} "
            f"Max={max_p:.4f} "
            f"Chunks={len(chunk_probs)}"
        )


# ============================================================
# ARRAYS
# ============================================================

y_true = np.array(
    [r["label"] for r in records]
)

y_score = np.array(
    [r["mean"] for r in records]
)


# ============================================================
# ROC-AUC
# ============================================================

auc = roc_auc_score(
    y_true,
    y_score
)

print("\n" + "=" * 70)
print("VALIDATION ROC-AUC")
print("=" * 70)

print(
    f"ROC-AUC: {auc:.4f}"
)


# ============================================================
# THRESHOLD SEARCH
# ============================================================

results = []

thresholds = np.arange(
    0.05,
    0.951,
    0.01
)

for threshold in thresholds:

    y_pred = (
        y_score >= threshold
    ).astype(int)

    acc = accuracy_score(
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

    results.append(
        {
            "threshold": threshold,
            "accuracy": acc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "cm": cm
        }
    )


# ============================================================
# BEST F1
# ============================================================

best = max(
    results,
    key=lambda x: (
        x["f1"],
        x["accuracy"]
    )
)


# ============================================================
# PRINT BEST
# ============================================================

print("\n" + "=" * 70)
print("BEST VALIDATION THRESHOLD")
print("=" * 70)

print(
    f"Threshold : {best['threshold']:.2f}"
)

print(
    f"Accuracy  : {best['accuracy']:.4f}"
)

print(
    f"Precision : {best['precision']:.4f}"
)

print(
    f"Recall    : {best['recall']:.4f}"
)

print(
    f"F1 Score  : {best['f1']:.4f}"
)

print("\nConfusion Matrix:")
print(
    best["cm"]
)


# ============================================================
# TOP 10 THRESHOLDS
# ============================================================

print("\n" + "=" * 70)
print("TOP VALIDATION THRESHOLDS")
print("=" * 70)

top_results = sorted(
    results,
    key=lambda x: (
        x["f1"],
        x["accuracy"]
    ),
    reverse=True
)[:10]

print(
    "\nThreshold | Accuracy | Precision | Recall | F1"
)

print("-" * 55)

for r in top_results:

    print(
        f"{r['threshold']:.2f}      | "
        f"{r['accuracy']:.4f}   | "
        f"{r['precision']:.4f}    | "
        f"{r['recall']:.4f} | "
        f"{r['f1']:.4f}"
    )


# ============================================================
# LOCKED THRESHOLD
# ============================================================

LOCKED_THRESHOLD = best["threshold"]

print("\n" + "=" * 70)
print("THRESHOLD LOCKED FOR FINAL TEST")
print("=" * 70)

print(
    f"LOCKED THRESHOLD = {LOCKED_THRESHOLD:.2f}"
)

print(
    "\nThis threshold was selected ONLY using validation."
)

print(
    "external_final_split\\test remains untouched."
)

print("=" * 70)