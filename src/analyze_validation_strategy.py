import os
import numpy as np
import torch
import torchaudio

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from e4_model import E4MultiScaleCNN


BASE_DIR = r"E:\AudioDeepfakeProject"

VAL_DIR = os.path.join(
    BASE_DIR,
    "external_unseen_split",
    "val"
)

CHECKPOINT = os.path.join(
    BASE_DIR,
    "checkpoints",
    "best_e4_gan_unseen.pt"
)

SAMPLE_RATE = 16000
NUM_SAMPLES = 32000

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ------------------------------------------------------------
# LOAD AUDIO
# Same preprocessing as final evaluation
# ------------------------------------------------------------

def load_audio(path):

    waveform, sr = torchaudio.load(path)

    # Convert to mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(
            dim=0,
            keepdim=True
        )

    # Resample to 16 kHz
    if sr != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(
            waveform,
            sr,
            SAMPLE_RATE
        )

    # Remove channel dimension
    waveform = waveform.squeeze(0)

    # IMPORTANT:
    # Normalize the WHOLE recording
    # before creating chunks.
    peak = waveform.abs().max()

    if peak > 0:
        waveform = waveform / peak

    return waveform


# ------------------------------------------------------------
# MAKE 2-SECOND CHUNKS
# ------------------------------------------------------------

def make_chunks(waveform):

    chunks = []

    for start in range(
        0,
        len(waveform),
        NUM_SAMPLES
    ):

        chunk = waveform[
            start:start + NUM_SAMPLES
        ]

        # Pad final chunk if shorter than 2 seconds
        if len(chunk) < NUM_SAMPLES:

            padded = torch.zeros(
                NUM_SAMPLES,
                dtype=waveform.dtype
            )

            padded[:len(chunk)] = chunk

            chunk = padded

        chunks.append(chunk)

    return chunks


# ------------------------------------------------------------
# LOAD MODEL
# ------------------------------------------------------------

model = E4MultiScaleCNN().to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


# ------------------------------------------------------------
# GET RECORDING-LEVEL CHUNK SCORES
# ------------------------------------------------------------

recordings = []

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
            (".wav", ".ogg", ".mp3", ".flac")
        ):
            continue

        path = os.path.join(
            folder,
            filename
        )

        # Load + resample + whole-recording normalization
        waveform = load_audio(path)

        # Create 2-second chunks
        chunks = make_chunks(waveform)

        probs = []

        with torch.no_grad():

            for chunk in chunks:

                # Model expects:
                # [batch, channel, samples]
                x = chunk.reshape(
                    1,
                    1,
                    NUM_SAMPLES
                ).to(DEVICE)

                logits = model(x)

                prob = torch.sigmoid(
                    logits
                ).item()

                probs.append(prob)

        recordings.append({
            "name": filename,
            "label": label,
            "probs": np.array(probs)
        })


# ------------------------------------------------------------
# VALIDATION INFORMATION
# ------------------------------------------------------------

print("=" * 75)
print("VALIDATION AGGREGATION + THRESHOLD SEARCH")
print("=" * 75)

print(
    f"Validation recordings: {len(recordings)}"
)


# ------------------------------------------------------------
# AGGREGATION FUNCTIONS
# ------------------------------------------------------------

def aggregate(probs, method):

    if method == "mean":

        return np.mean(probs)

    if method == "median":

        return np.median(probs)

    if method == "top2":

        k = min(
            2,
            len(probs)
        )

        return np.mean(
            np.sort(probs)[-k:]
        )

    if method == "top3":

        k = min(
            3,
            len(probs)
        )

        return np.mean(
            np.sort(probs)[-k:]
        )

    raise ValueError(
        f"Unknown aggregation method: {method}"
    )


methods = [
    "mean",
    "median",
    "top2",
    "top3"
]


# ------------------------------------------------------------
# SEARCH BEST OVERALL STRATEGY
# ------------------------------------------------------------

best = None

for method in methods:

    scores = []

    targets = []

    for recording in recordings:

        score = aggregate(
            recording["probs"],
            method
        )

        scores.append(score)

        targets.append(
            recording["label"]
        )

    for threshold in np.arange(
        0.30,
        0.71,
        0.01
    ):

        predictions = [
            1 if p >= threshold else 0
            for p in scores
        ]

        acc = accuracy_score(
            targets,
            predictions
        )

        precision = precision_score(
            targets,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            targets,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            targets,
            predictions,
            zero_division=0
        )

        candidate = (
            f1,
            acc,
            method,
            threshold,
            precision,
            recall
        )

        if best is None or candidate > best:

            best = candidate


# ------------------------------------------------------------
# BEST OVERALL RESULT
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("BEST VALIDATION STRATEGY")
print("=" * 75)

f1, acc, method, threshold, precision, recall = best

print(
    f"Aggregation : {method}"
)

print(
    f"Threshold   : {threshold:.2f}"
)

print(
    f"Accuracy    : {acc:.4f}"
)

print(
    f"Precision   : {precision:.4f}"
)

print(
    f"Recall      : {recall:.4f}"
)

print(
    f"F1          : {f1:.4f}"
)


# ------------------------------------------------------------
# BEST RESULT FOR EACH AGGREGATION
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("BEST RESULT FOR EACH AGGREGATION")
print("=" * 75)

for method in methods:

    scores = [
        aggregate(
            recording["probs"],
            method
        )
        for recording in recordings
    ]

    targets = [
        recording["label"]
        for recording in recordings
    ]

    method_best = None

    for threshold in np.arange(
        0.30,
        0.71,
        0.01
    ):

        predictions = [
            1 if p >= threshold else 0
            for p in scores
        ]

        acc = accuracy_score(
            targets,
            predictions
        )

        precision = precision_score(
            targets,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            targets,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            targets,
            predictions,
            zero_division=0
        )

        result = (
            f1,
            acc,
            threshold,
            precision,
            recall
        )

        if method_best is None or result > method_best:

            method_best = result

    f1, acc, threshold, precision, recall = method_best

    print(
        f"{method:8s} | "
        f"Threshold={threshold:.2f} | "
        f"Acc={acc:.3f} | "
        f"Precision={precision:.3f} | "
        f"Recall={recall:.3f} | "
        f"F1={f1:.3f}"
    )


# ------------------------------------------------------------
# IMPORTANT
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("IMPORTANT")
print("=" * 75)

print(
    "This analysis uses VALIDATION recordings only."
)

print(
    "The final TEST recordings were NOT used."
)

print(
    "The selected strategy can now be considered "
    "for the untouched test evaluation."
)

print("=" * 75)