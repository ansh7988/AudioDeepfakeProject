import sys
from pathlib import Path

import torch
import torchaudio
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# =========================================================
# PATHS
# =========================================================

ROOT = Path(r"E:\AudioDeepfakeProject")

MODEL_PATH = ROOT / "checkpoints" / "best_e4_gan_final_v2.pt"

DATASET = ROOT / "external_final_split"

VAL_DIR = DATASET / "val"
TEST_DIR = DATASET / "test"

TARGET_SR = 16000
CHUNK_SAMPLES = 32000

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =========================================================
# MODEL
# =========================================================

from e4_model import E4MultiScaleCNN


def load_model():

    model = E4MultiScaleCNN().to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    if "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]

    elif "state_dict" in checkpoint:
        state = checkpoint["state_dict"]

    else:
        state = checkpoint

    state = {
        k.replace("module.", "", 1): v
        for k, v in state.items()
    }

    model.load_state_dict(state)
    model.eval()

    return model


# =========================================================
# AUDIO
# =========================================================

def load_audio(path):

    try:

        waveform, sr = torchaudio.load(str(path))

    except Exception:

        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory() as td:

            wav_path = Path(td) / "audio.wav"

            cmd = [
                "ffmpeg",
                "-y",
                "-i",
                str(path),
                "-ac",
                "1",
                "-ar",
                str(TARGET_SR),
                str(wav_path)
            ]

            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )

            if result.returncode != 0:
                raise RuntimeError(
                    f"FFmpeg failed: {path}"
                )

            waveform, sr = torchaudio.load(
                str(wav_path)
            )

    # MONO
    if waveform.shape[0] > 1:
        waveform = waveform.mean(
            dim=0,
            keepdim=True
        )

    # RESAMPLE
    if sr != TARGET_SR:

        resampler = torchaudio.transforms.Resample(
            sr,
            TARGET_SR
        )

        waveform = resampler(waveform)

    # WHOLE RECORDING NORMALIZATION
    peak = waveform.abs().max()

    if peak > 0:
        waveform = waveform / peak

    return waveform


# =========================================================
# CHUNKS
# =========================================================

def make_chunks(waveform):

    chunks = []

    total = waveform.shape[1]

    for start in range(
        0,
        total,
        CHUNK_SAMPLES
    ):

        chunk = waveform[
            :,
            start:start + CHUNK_SAMPLES
        ]

        if chunk.shape[1] < CHUNK_SAMPLES:

            chunk = F.pad(
                chunk,
                (0, CHUNK_SAMPLES - chunk.shape[1])
            )

        chunks.append(chunk)

    return chunks


# =========================================================
# RECORDING PREDICTION
# =========================================================

@torch.no_grad()
def get_chunk_scores(model, path):

    waveform = load_audio(path)

    chunks = make_chunks(waveform)

    scores = []

    for chunk in chunks:

        x = chunk.unsqueeze(0).to(DEVICE)

        logits = model(x)

        p = torch.sigmoid(logits).item()

        scores.append(p)

    return np.array(scores)


# =========================================================
# AGGREGATION METHODS
# =========================================================

def aggregate(scores):

    scores = np.asarray(
        scores,
        dtype=np.float32
    )

    sorted_scores = np.sort(
        scores
    )[::-1]

    n = len(scores)

    top3 = sorted_scores[
        :min(3, n)
    ].mean()

    top5 = sorted_scores[
        :min(5, n)
    ].mean()

    # Fraction of chunks showing moderate evidence
    frac25 = np.mean(
        scores >= 0.25
    )

    # Fraction showing stronger evidence
    frac30 = np.mean(
        scores >= 0.30
    )

    # A robust score:
    #
    # overall evidence +
    # strongest regions +
    # consistency
    #
    # The formula is FIXED before test evaluation.
    robust = (
        0.50 * scores.mean()
        + 0.30 * top3
        + 0.20 * frac25
    )

    return {
        "mean": float(scores.mean()),
        "top3": float(top3),
        "top5": float(top5),
        "max": float(scores.max()),
        "frac25": float(frac25),
        "frac30": float(frac30),
        "robust": float(robust)
    }


# =========================================================
# LOAD RECORDINGS
# =========================================================

def collect_recordings(directory):

    items = []

    for label_name, label in [
        ("real", 0),
        ("fake", 1)
    ]:

        folder = directory / label_name

        if not folder.exists():
            continue

        for path in sorted(folder.iterdir()):

            if path.suffix.lower() in [
                ".wav",
                ".mp3",
                ".ogg",
                ".m4a",
                ".flac"
            ]:

                items.append(
                    (path, label)
                )

    return items


# =========================================================
# RUN DATASET
# =========================================================

def process_dataset(
    model,
    directory
):

    recordings = collect_recordings(
        directory
    )

    results = []

    print(
        f"\nProcessing {len(recordings)} recordings:"
        f" {directory.name}"
    )

    for i, (path, label) in enumerate(
        recordings,
        start=1
    ):

        try:

            scores = get_chunk_scores(
                model,
                path
            )

            agg = aggregate(scores)

            results.append({
                "file": path.name,
                "label": label,
                **agg
            })

            print(
                f"[{i:03d}/{len(recordings):03d}] "
                f"{path.name:<25} "
                f"Mean={agg['mean']:.3f} "
                f"Robust={agg['robust']:.3f}"
            )

        except Exception as e:

            print(
                f"\nERROR: {path.name}"
            )

            print(e)

    return results


# =========================================================
# FIND VALIDATION THRESHOLD
# =========================================================

def find_threshold(results, key):

    y = np.array([
        x["label"]
        for x in results
    ])

    scores = np.array([
        x[key]
        for x in results
    ])

    best = None

    # Fixed grid
    for threshold in np.arange(
        0.05,
        0.96,
        0.01
    ):

        pred = (
            scores >= threshold
        ).astype(int)

        f1 = f1_score(
            y,
            pred,
            zero_division=0
        )

        acc = accuracy_score(
            y,
            pred
        )

        if (
            best is None
            or f1 > best["f1"]
        ):

            best = {
                "threshold": float(threshold),
                "f1": float(f1),
                "accuracy": float(acc)
            }

    return best


# =========================================================
# TEST
# =========================================================

def evaluate(
    results,
    key,
    threshold
):

    y = np.array([
        x["label"]
        for x in results
    ])

    scores = np.array([
        x[key]
        for x in results
    ])

    pred = (
        scores >= threshold
    ).astype(int)

    acc = accuracy_score(
        y,
        pred
    )

    precision = precision_score(
        y,
        pred,
        zero_division=0
    )

    recall = recall_score(
        y,
        pred,
        zero_division=0
    )

    f1 = f1_score(
        y,
        pred,
        zero_division=0
    )

    auc = roc_auc_score(
        y,
        scores
    )

    cm = confusion_matrix(
        y,
        pred
    )

    tn, fp, fn, tp = cm.ravel()

    far = fp / (fp + tn)

    frr = fn / (fn + tp)

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
        "far": far,
        "frr": frr,
        "cm": cm
    }


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 70)
    print("        E4 V2 ROBUSTNESS EVALUATION")
    print("=" * 70)

    print(
        f"\nDevice : {DEVICE}"
    )

    print(
        f"Model  : {MODEL_PATH}"
    )

    print(
        "\nIMPORTANT:"
        "\nThresholds are selected ONLY from validation."
        "\nTest set is kept untouched."
    )

    model = load_model()

    # -----------------------------------------------------
    # VALIDATION
    # -----------------------------------------------------

    val_results = process_dataset(
        model,
        VAL_DIR
    )

    # -----------------------------------------------------
    # TEST
    # -----------------------------------------------------

    test_results = process_dataset(
        model,
        TEST_DIR
    )

    methods = [
        "mean",
        "top3",
        "top5",
        "max",
        "frac25",
        "frac30",
        "robust"
    ]

    # -----------------------------------------------------
    # SELECT THRESHOLD ON VALIDATION
    # -----------------------------------------------------

    print("\n")
    print("=" * 70)
    print("VALIDATION-BASED THRESHOLDS")
    print("=" * 70)

    thresholds = {}

    for method in methods:

        best = find_threshold(
            val_results,
            method
        )

        thresholds[method] = best["threshold"]

        print(
            f"{method:<10} "
            f"Threshold={best['threshold']:.2f} "
            f"Val F1={best['f1']:.4f} "
            f"Val Acc={best['accuracy']:.4f}"
        )

    # -----------------------------------------------------
    # TEST
    # -----------------------------------------------------

    print("\n")
    print("=" * 70)
    print("HELD-OUT TEST RESULTS")
    print("=" * 70)

    for method in methods:

        result = evaluate(
            test_results,
            method,
            thresholds[method]
        )

        print("\n" + "-" * 70)

        print(
            f"METHOD: {method.upper()}"
        )

        print(
            f"Threshold : {thresholds[method]:.2f}"
        )

        print(
            f"Accuracy  : {result['accuracy']:.4f}"
        )

        print(
            f"Precision : {result['precision']:.4f}"
        )

        print(
            f"Recall    : {result['recall']:.4f}"
        )

        print(
            f"F1        : {result['f1']:.4f}"
        )

        print(
            f"ROC-AUC   : {result['auc']:.4f}"
        )

        print(
            f"FAR       : {result['far']:.4f}"
        )

        print(
            f"FRR       : {result['frr']:.4f}"
        )

        print(
            f"CM:\n{result['cm']}"
        )

    # -----------------------------------------------------
    # KRIT DIAGNOSTIC
    # -----------------------------------------------------

    krit = [
        x for x in test_results
        if x["file"].lower() == "krit.wav"
    ]

    if krit:

        k = krit[0]

        print("\n")
        print("=" * 70)
        print("KRIT.WAV DIAGNOSTIC")
        print("=" * 70)

        for method in methods:

            score = k[method]

            threshold = thresholds[method]

            prediction = (
                "FAKE"
                if score >= threshold
                else "REAL"
            )

            print(
                f"{method:<10} "
                f"Score={score:.4f} "
                f"Threshold={threshold:.2f} "
                f"=> {prediction}"
            )

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()