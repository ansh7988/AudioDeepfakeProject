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

CHECKPOINT = (
    r"E:\AudioDeepfakeProject\checkpoints"
    r"\best_e4_gan_final_v2.pt"
)

SAMPLE_RATE = 16000
NUM_SAMPLES = 16000 * 2

# Existing final mean threshold
MEAN_THRESHOLD = 0.26

# Top-K thresholds
TOP3_THRESHOLD = 0.41
TOP5_THRESHOLD = 0.41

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

        print(
            f"  FFmpeg fallback: {os.path.basename(path)}"
        )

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

    # Convert to mono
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

                padded[
                    :chunk.shape[0]
                ] = chunk

                chunk = padded

            chunks.append(chunk)

    return chunks


# ============================================================
# CHUNK PREDICTIONS
# ============================================================

def get_chunk_probabilities(
    model,
    chunks
):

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

    return probabilities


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

    probabilities = get_chunk_probabilities(
        model,
        chunks
    )

    # Mean over all chunks
    mean_probability = float(
        np.mean(probabilities)
    )

    # Top-3 chunk mean
    top3_values = np.sort(
        probabilities
    )[-min(3, len(probabilities)):]

    top3_probability = float(
        np.mean(top3_values)
    )

    # Top-5 chunk mean
    top5_values = np.sort(
        probabilities
    )[-min(5, len(probabilities)):]

    top5_probability = float(
        np.mean(top5_values)
    )

    mean_prediction = int(
        mean_probability >= MEAN_THRESHOLD
    )

    top3_prediction = int(
        top3_probability >= TOP3_THRESHOLD
    )

    top5_prediction = int(
        top5_probability >= TOP5_THRESHOLD
    )

    return (
        mean_probability,
        top3_probability,
        top5_probability,
        mean_prediction,
        top3_prediction,
        top5_prediction,
        probabilities
    )


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("FINAL CHECKPOINT - TOP-K AGGREGATION EVALUATION")
print("=" * 70)

print("Device        :", DEVICE)
print("Checkpoint    :", CHECKPOINT)
print("Mean Threshold:", MEAN_THRESHOLD)
print("Top-3 Threshold:", TOP3_THRESHOLD)
print("Top-5 Threshold:", TOP5_THRESHOLD)

print("\nWARNING:")
print("No training is performed.")
print("No threshold selection is performed.")
print("Same final test set and final checkpoint are used.")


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

results = {
    "mean": {
        "y_true": [],
        "y_pred": [],
        "y_score": []
    },

    "top3": {
        "y_true": [],
        "y_pred": [],
        "y_score": []
    },

    "top5": {
        "y_true": [],
        "y_pred": [],
        "y_score": []
    }
}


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

        try:

            (
                mean_score,
                top3_score,
                top5_score,
                mean_prediction,
                top3_prediction,
                top5_prediction,
                chunk_probs
            ) = predict_recording(
                model,
                path
            )

        except Exception as e:

            print(
                f"\nERROR processing {filename}:"
                f" {e}"
            )

            continue

        # Store Mean
        results["mean"]["y_true"].append(
            label
        )

        results["mean"]["y_pred"].append(
            mean_prediction
        )

        results["mean"]["y_score"].append(
            mean_score
        )

        # Store Top-3
        results["top3"]["y_true"].append(
            label
        )

        results["top3"]["y_pred"].append(
            top3_prediction
        )

        results["top3"]["y_score"].append(
            top3_score
        )

        # Store Top-5
        results["top5"]["y_true"].append(
            label
        )

        results["top5"]["y_pred"].append(
            top5_prediction
        )

        results["top5"]["y_score"].append(
            top5_score
        )

        actual_label = (
            "FAKE"
            if label == 1
            else "REAL"
        )

        mean_label = (
            "FAKE"
            if mean_prediction == 1
            else "REAL"
        )

        top3_label = (
            "FAKE"
            if top3_prediction == 1
            else "REAL"
        )

        top5_label = (
            "FAKE"
            if top5_prediction == 1
            else "REAL"
        )

        print(
            f"{actual_label:4s} "
            f"{filename:20s} "
            f"Mean={mean_score:.4f} "
            f"Top3={top3_score:.4f} "
            f"Top5={top5_score:.4f} "
            f"| M={mean_label:4s} "
            f"T3={top3_label:4s} "
            f"T5={top5_label:4s}"
        )


# ============================================================
# METRICS FUNCTION
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
    y_score
):

    y_true = np.array(
        y_true
    )

    y_pred = np.array(
        y_pred
    )

    y_score = np.array(
        y_score
    )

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
        y_pred,
        labels=[0, 1]
    )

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

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
        "cm": cm,
        "far": far,
        "frr": frr
    }


# ============================================================
# CALCULATE ALL RESULTS
# ============================================================

mean_metrics = calculate_metrics(
    results["mean"]["y_true"],
    results["mean"]["y_pred"],
    results["mean"]["y_score"]
)

top3_metrics = calculate_metrics(
    results["top3"]["y_true"],
    results["top3"]["y_pred"],
    results["top3"]["y_score"]
)

top5_metrics = calculate_metrics(
    results["top5"]["y_true"],
    results["top5"]["y_pred"],
    results["top5"]["y_score"]
)


# ============================================================
# PRINT RESULT
# ============================================================

def print_result(
    name,
    metrics,
    threshold
):

    print("\n" + "-" * 70)
    print(name)
    print("-" * 70)

    print(
        f"Threshold    : {threshold:.2f}"
    )

    print(
        f"ROC-AUC      : {metrics['auc']:.4f}"
    )

    print(
        f"Accuracy     : {metrics['accuracy']:.4f}"
    )

    print(
        f"Precision    : {metrics['precision']:.4f}"
    )

    print(
        f"Recall       : {metrics['recall']:.4f}"
    )

    print(
        f"F1 Score     : {metrics['f1']:.4f}"
    )

    print(
        f"FAR          : {metrics['far']:.4f}"
    )

    print(
        f"FRR          : {metrics['frr']:.4f}"
    )

    print("\nConfusion Matrix:")

    print(
        metrics["cm"]
    )


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n" + "=" * 70)
print("FINAL TOP-K RESULTS")
print("=" * 70)

print(
    "Test Samples:",
    len(results["mean"]["y_true"])
)

print_result(
    "MEAN AGGREGATION",
    mean_metrics,
    MEAN_THRESHOLD
)

print_result(
    "TOP-3 AGGREGATION",
    top3_metrics,
    TOP3_THRESHOLD
)

print_result(
    "TOP-5 AGGREGATION",
    top5_metrics,
    TOP5_THRESHOLD
)


# ============================================================
# COMPARISON TABLE
# ============================================================

print("\n" + "=" * 70)
print("COMPARISON")
print("=" * 70)

print()

print(
    f"{'Method':<20}"
    f"{'Accuracy':<12}"
    f"{'Precision':<12}"
    f"{'Recall':<12}"
    f"{'F1':<12}"
    f"{'AUC':<12}"
)

print("-" * 70)

print(
    f"{'Mean':<20}"
    f"{mean_metrics['accuracy']:.4f}      "
    f"{mean_metrics['precision']:.4f}      "
    f"{mean_metrics['recall']:.4f}      "
    f"{mean_metrics['f1']:.4f}      "
    f"{mean_metrics['auc']:.4f}"
)

print(
    f"{'Top-3':<20}"
    f"{top3_metrics['accuracy']:.4f}      "
    f"{top3_metrics['precision']:.4f}      "
    f"{top3_metrics['recall']:.4f}      "
    f"{top3_metrics['f1']:.4f}      "
    f"{top3_metrics['auc']:.4f}"
)

print(
    f"{'Top-5':<20}"
    f"{top5_metrics['accuracy']:.4f}      "
    f"{top5_metrics['precision']:.4f}      "
    f"{top5_metrics['recall']:.4f}      "
    f"{top5_metrics['f1']:.4f}      "
    f"{top5_metrics['auc']:.4f}"
)


# ============================================================
# FINAL COUNTS
# ============================================================

print("\n" + "=" * 70)
print("FINAL COUNTS")
print("=" * 70)

print(
    "Evaluated recordings:",
    len(results["mean"]["y_true"])
)

print(
    "Expected recordings : 30"
)

if len(results["mean"]["y_true"]) == 30:

    print(
        "STATUS: ALL 30 RECORDINGS EVALUATED"
    )

else:

    print(
        "STATUS: WARNING - NOT ALL RECORDINGS WERE EVALUATED"
    )

print("=" * 70)