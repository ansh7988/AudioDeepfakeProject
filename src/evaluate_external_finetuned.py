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

REAL_DIR = os.path.join(
    BASE_DIR, "external_dataset", "real"
)

FAKE_DIR = os.path.join(
    BASE_DIR, "external_dataset", "fake"
)

CHECKPOINT = os.path.join(
    BASE_DIR,
    "checkpoints",
    "best_e4_gan_external.pt"
)

TARGET_SR = 16000
CHUNK_SIZE = 32000

THRESHOLD = 0.5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# LOAD AUDIO
# ============================================================

def load_audio(path):

    waveform, sr = torchaudio.load(path)

    # [channels, samples] -> [samples]
    if waveform.dim() == 2:
        waveform = waveform.mean(dim=0)

    waveform = waveform.contiguous()

    # Resample
    if sr != TARGET_SR:

        waveform = torchaudio.functional.resample(
            waveform.unsqueeze(0),
            sr,
            TARGET_SR
        ).squeeze(0)

    # Peak normalization
    waveform = waveform / (
        waveform.abs().max() + 1e-8
    )

    return waveform.contiguous()


# ============================================================
# CHUNK AUDIO
# ============================================================

def split_into_chunks(waveform):

    chunks = []

    total = waveform.shape[0]

    for start in range(
        0,
        total,
        CHUNK_SIZE
    ):

        chunk = waveform[
            start:start + CHUNK_SIZE
        ]

        # Pad final chunk
        if chunk.shape[0] < CHUNK_SIZE:

            padding = (
                CHUNK_SIZE - chunk.shape[0]
            )

            chunk = torch.nn.functional.pad(
                chunk,
                (0, padding)
            )

        # HARD CHECK
        if chunk.shape[0] != CHUNK_SIZE:
            raise RuntimeError(
                f"Invalid chunk shape: {chunk.shape}"
            )

        chunks.append(
            chunk.contiguous()
        )

    return chunks


# ============================================================
# PREDICT ONE RECORDING
# ============================================================

@torch.no_grad()
def predict_recording(model, path):

    waveform = load_audio(path)

    chunks = split_into_chunks(waveform)

    probabilities = []

    for chunk in chunks:

        # chunk = [32000]

        x = chunk.reshape(
            1,
            1,
            CHUNK_SIZE
        )

        # Move AFTER shape construction
        x = x.to(DEVICE)

        # ----------------------------------------------------
        # HARD SHAPE CHECK
        # ----------------------------------------------------

        if x.shape != (
            1,
            1,
            CHUNK_SIZE
        ):

            raise RuntimeError(
                f"BAD MODEL INPUT SHAPE: {x.shape}"
            )

        # ----------------------------------------------------
        # MODEL
        # ----------------------------------------------------

        logits = model(x)

        probability = torch.sigmoid(
            logits
        ).item()

        probabilities.append(
            probability
        )

    # --------------------------------------------------------
    # RECORDING LEVEL AGGREGATION
    # --------------------------------------------------------

    recording_probability = float(
        np.mean(probabilities)
    )

    prediction = int(
        recording_probability >= THRESHOLD
    )

    return (
        prediction,
        recording_probability,
        probabilities
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print(
        "E4 + GAN-2 + EXTERNAL FINE-TUNED "
        "MODEL EVALUATION"
    )
    print("=" * 60)

    print(
        f"Device     : {DEVICE}"
    )

    print(
        f"Checkpoint : {CHECKPOINT}"
    )

    print(
        f"Threshold  : {THRESHOLD}"
    )

    # ========================================================
    # MODEL
    # ========================================================

    model = E4MultiScaleCNN().to(
        DEVICE
    )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE
    )

    if "model_state_dict" in checkpoint:

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

    else:

        model.load_state_dict(
            checkpoint
        )

    model.eval()

    print(
        "\nModel loaded successfully."
    )

    # ========================================================
    # FILES
    # ========================================================

    real_files = sorted(
        os.path.join(REAL_DIR, f)
        for f in os.listdir(REAL_DIR)
        if f.lower().endswith(
            (".wav", ".ogg", ".mp3")
        )
    )

    fake_files = sorted(
        os.path.join(FAKE_DIR, f)
        for f in os.listdir(FAKE_DIR)
        if f.lower().endswith(
            (".wav", ".ogg", ".mp3")
        )
    )

    print(
        f"\nREAL recordings : {len(real_files)}"
    )

    print(
        f"FAKE recordings : {len(fake_files)}"
    )

    # ========================================================
    # EVALUATION
    # ========================================================

    y_true = []
    y_pred = []
    y_prob = []

    print("\n" + "=" * 60)
    print(
        "RECORDING-LEVEL RESULTS"
    )
    print("=" * 60)

    # ========================================================
    # REAL
    # ========================================================

    for path in real_files:

        pred, prob, chunk_probs = (
            predict_recording(
                model,
                path
            )
        )

        y_true.append(0)
        y_pred.append(pred)
        y_prob.append(prob)

        prediction_text = (
            "FAKE"
            if pred == 1
            else "REAL"
        )

        print(
            f"{os.path.basename(path):20s} "
            f"TRUE=REAL  "
            f"P(fake)={prob:.4f}  "
            f"PRED={prediction_text}  "
            f"chunks={len(chunk_probs)}"
        )

    # ========================================================
    # FAKE
    # ========================================================

    for path in fake_files:

        pred, prob, chunk_probs = (
            predict_recording(
                model,
                path
            )
        )

        y_true.append(1)
        y_pred.append(pred)
        y_prob.append(prob)

        prediction_text = (
            "FAKE"
            if pred == 1
            else "REAL"
        )

        print(
            f"{os.path.basename(path):20s} "
            f"TRUE=FAKE  "
            f"P(fake)={prob:.4f}  "
            f"PRED={prediction_text}  "
            f"chunks={len(chunk_probs)}"
        )

    # ========================================================
    # METRICS
    # ========================================================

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
        y_prob
    )

    cm = confusion_matrix(
        y_true,
        y_pred
    )

    # ========================================================
    # FINAL
    # ========================================================

    print("\n" + "=" * 60)
    print(
        "FINAL EXTERNAL VALIDATION RESULTS"
    )
    print("=" * 60)

    print(
        f"Total Samples : {len(y_true)}"
    )

    print(
        f"Accuracy      : {accuracy:.4f}"
    )

    print(
        f"Precision     : {precision:.4f}"
    )

    print(
        f"Recall        : {recall:.4f}"
    )

    print(
        f"F1 Score      : {f1:.4f}"
    )

    print(
        f"ROC-AUC       : {auc:.4f}"
    )

    print("\nConfusion Matrix:")

    print(cm)

    print("\nRows    = Actual")
    print("Columns = Predicted")

    print(
        "[[REAL→REAL, REAL→FAKE],"
    )

    print(
        " [FAKE→REAL, FAKE→FAKE]]"
    )

    print("=" * 60)


if __name__ == "__main__":
    main()