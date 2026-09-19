import os
import glob
import numpy as np
import torch
import torchaudio
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from e4_model import E4MultiScaleCNN


# ============================================================
# PATHS
# ============================================================

CHECKPOINT_PATH = r"E:\AudioDeepfakeProject\checkpoints\best_e4_gan_v2.pt"

REAL_DIR = r"E:\AudioDeepfakeProject\external_dataset\real"
FAKE_DIR = r"E:\AudioDeepfakeProject\external_dataset\fake"

TARGET_SR = 16000
CHUNK_SECONDS = 2
CHUNK_SAMPLES = TARGET_SR * CHUNK_SECONDS

# IMPORTANT:
# This is the threshold previously used for E4 + GAN-2.
THRESHOLD = 0.48

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# AUDIO LOADING
# ============================================================

def load_audio(path):
    waveform, sr = torchaudio.load(path)

    # Mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample
    if sr != TARGET_SR:
        waveform = torchaudio.functional.resample(
            waveform,
            sr,
            TARGET_SR
        )

    waveform = waveform.squeeze(0)

    # Same peak normalization used by baseline external evaluator
    waveform = waveform / (waveform.abs().max() + 1e-8)

    return waveform


# ============================================================
# CHUNK AUDIO
# ============================================================

def make_chunks(waveform):
    chunks = []

    length = waveform.shape[0]

    if length < CHUNK_SAMPLES:
        padded = torch.zeros(CHUNK_SAMPLES)
        padded[:length] = waveform
        chunks.append(padded)

    else:
        for start in range(0, length, CHUNK_SAMPLES):
            chunk = waveform[start:start + CHUNK_SAMPLES]

            if chunk.shape[0] < CHUNK_SAMPLES:
                padded = torch.zeros(CHUNK_SAMPLES)
                padded[:chunk.shape[0]] = chunk
                chunk = padded

            chunks.append(chunk)

    return chunks


# ============================================================
# MODEL
# ============================================================

print("\n========================================")
print("E4 + GAN-2 EXTERNAL EVALUATION")
print("========================================")
print(f"Device    : {DEVICE}")
print(f"Checkpoint: {CHECKPOINT_PATH}")
print(f"Threshold : {THRESHOLD}")
print("========================================\n")


model = E4MultiScaleCNN().to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE
)

# GAN-2 checkpoint stores model_state_dict
if "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
else:
    model.load_state_dict(checkpoint)

model.eval()


# ============================================================
# FILES
# ============================================================

real_files = sorted(
    glob.glob(os.path.join(REAL_DIR, "*.ogg")) +
    glob.glob(os.path.join(REAL_DIR, "*.wav")) +
    glob.glob(os.path.join(REAL_DIR, "*.mp3"))
)

fake_files = sorted(
    glob.glob(os.path.join(FAKE_DIR, "*.ogg")) +
    glob.glob(os.path.join(FAKE_DIR, "*.wav")) +
    glob.glob(os.path.join(FAKE_DIR, "*.mp3"))
)

print(f"Real files : {len(real_files)}")
print(f"Fake files : {len(fake_files)}")


# ============================================================
# PREDICT ONE RECORDING
# ============================================================

def predict_recording(path):

    waveform = load_audio(path)

    chunks = make_chunks(waveform)

    probs = []

    with torch.no_grad():

        for chunk in chunks:

            x = chunk.unsqueeze(0).unsqueeze(0).to(DEVICE)

            logits = model(x)

            probability = torch.sigmoid(logits).item()

            probs.append(probability)

    # Recording-level probability
    final_probability = float(np.mean(probs))

    prediction = 1 if final_probability >= THRESHOLD else 0

    return final_probability, prediction, len(chunks)


# ============================================================
# EVALUATION
# ============================================================

y_true = []
y_pred = []
y_prob = []

print("\n----------------------------------------")
print("REAL RECORDINGS")
print("----------------------------------------")

for path in real_files:

    probability, prediction, chunks = predict_recording(path)

    y_true.append(0)
    y_pred.append(prediction)
    y_prob.append(probability)

    print(
        f"{os.path.basename(path):35s} "
        f"prob={probability:.4f} "
        f"pred={'FAKE' if prediction else 'REAL ':5s} "
        f"chunks={chunks}"
    )


print("\n----------------------------------------")
print("FAKE / CLONED RECORDINGS")
print("----------------------------------------")

for path in fake_files:

    probability, prediction, chunks = predict_recording(path)

    y_true.append(1)
    y_pred.append(prediction)
    y_prob.append(probability)

    print(
        f"{os.path.basename(path):35s} "
        f"prob={probability:.4f} "
        f"pred={'FAKE' if prediction else 'REAL ':5s} "
        f"chunks={chunks}"
    )


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(y_true, y_pred)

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

try:
    auc = roc_auc_score(y_true, y_prob)
except ValueError:
    auc = float("nan")

cm = confusion_matrix(y_true, y_pred)

print("\n========================================")
print("E4 + GAN-2 EXTERNAL RESULTS")
print("========================================")

print(f"Total samples : {len(y_true)}")
print(f"Accuracy      : {accuracy:.4f}")
print(f"Precision     : {precision:.4f}")
print(f"Recall        : {recall:.4f}")
print(f"F1 Score      : {f1:.4f}")
print(f"ROC-AUC       : {auc:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\n========================================")
print("INTERPRETATION")
print("========================================")

tn, fp, fn, tp = cm.ravel()

print(f"REAL correctly detected : {tn}/{tn + fp}")
print(f"REAL wrongly called FAKE: {fp}/{tn + fp}")

print(f"FAKE correctly detected : {tp}/{tp + fn}")
print(f"FAKE wrongly called REAL: {fn}/{tp + fn}")

print("========================================\n")