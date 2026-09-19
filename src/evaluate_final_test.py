import os
import io
import subprocess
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

TEST_DIR = os.path.join(
    BASE_DIR,
    "external_final_split",
    "test"
)

CHECKPOINT = r"E:\AudioDeepfakeProject\checkpoints\best_e4_gan_final_v2.pt"
SAMPLE_RATE = 16000
NUM_SAMPLES = 16000 * 2

THRESHOLD = 0.26

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# AUDIO
# ============================================================

def load_audio(path):

    try:
        waveform, sr = torchaudio.load(path)

    except Exception:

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

    # WHOLE RECORDING normalization
    peak = waveform.abs().max()

    if peak > 0:
        waveform = waveform / peak

    return waveform


# ============================================================
# CHUNKS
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

def predict_recording(model, path):

    waveform = load_audio(path)

    chunks = make_chunks(waveform)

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

            p_fake = torch.sigmoid(
                logits
            ).item()

            probabilities.append(
                p_fake
            )

    mean_probability = float(
        np.mean(probabilities)
    )

    prediction = int(
        mean_probability >= THRESHOLD
    )

    return (
        mean_probability,
        prediction,
        probabilities
    )


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("FINAL UNTOUCHED TEST EVALUATION")
print("=" * 70)

print("Device    :", DEVICE)
print("Checkpoint:", CHECKPOINT)
print("Threshold :", THRESHOLD)

print("\nWARNING:")
print("This is the final untouched test set.")
print("No training or threshold selection will be performed.")


# ============================================================
# MODEL
# ============================================================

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

print("\nModel loaded successfully.")


# ============================================================
# TEST
# ============================================================

y_true = []
y_pred = []
y_score = []

print("\n" + "=" * 70)
print("RECORDING-LEVEL PREDICTIONS")
print("=" * 70)

for label_name, label in [
    ("real", 0),
    ("fake", 1)
]:

    folder = os.path.join(
        TEST_DIR,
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

        score, prediction, chunk_probs = (
            predict_recording(
                model,
                path
            )
        )

        y_true.append(label)
        y_pred.append(prediction)
        y_score.append(score)

        predicted_label = (
            "FAKE"
            if prediction == 1
            else "REAL"
        )

        actual_label = (
            "FAKE"
            if label == 1
            else "REAL"
        )

        status = (
            "PASS"
            if prediction == label
            else "FAIL"
        )

        print(
            f"{actual_label:4s} "
            f"{filename:20s} "
            f"P(fake)={score:.4f} "
            f"Prediction={predicted_label:4s} "
            f"{status}"
        )


# ============================================================
# METRICS
# ============================================================

y_true = np.array(y_true)
y_pred = np.array(y_pred)
y_score = np.array(y_score)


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

auc = roc_auc_score(
    y_true,
    y_score
)

cm = confusion_matrix(
    y_true,
    y_pred
)


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n" + "=" * 70)
print("FINAL TEST RESULTS")
print("=" * 70)

print(
    f"Test Samples : {len(y_true)}"
)

print(
    f"Threshold    : {THRESHOLD:.2f}"
)

print(
    f"ROC-AUC      : {auc:.4f}"
)

print(
    f"Accuracy     : {accuracy:.4f}"
)

print(
    f"Precision    : {precision:.4f}"
)

print(
    f"Recall       : {recall:.4f}"
)

print(
    f"F1 Score     : {f1:.4f}"
)

print("\nConfusion Matrix:")
print(cm)


# ============================================================
# FAR / FRR
# ============================================================

tn, fp, fn, tp = cm.ravel()

far = (
    fp / (fp + tn)
    if (fp + tn) > 0
    else 0
)

frr = (
    fn / (fn + tp)
    if (fn + tp) > 0
    else 0
)

print(
    f"\nFAR (Real -> Fake): {far:.4f}"
)

print(
    f"FRR (Fake -> Real): {frr:.4f}"
)


# ============================================================
# SUMMARY
# ============================================================

correct = int(
    np.sum(y_true == y_pred)
)

wrong = int(
    np.sum(y_true != y_pred)
)

print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)

print(
    f"Correct: {correct}/{len(y_true)}"
)

print(
    f"Wrong  : {wrong}/{len(y_true)}"
)

print(
    f"Final Accuracy: {accuracy * 100:.2f}%"
)

print("=" * 70)