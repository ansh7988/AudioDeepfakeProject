import sys
import torch
import torch.nn.functional as F
import torchaudio

from e4_model import E4MultiScaleCNN


TARGET_SR = 16000
TARGET_LEN = 32000
THRESHOLD = 0.44

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def preprocess_audio(path):

    waveform, sr = torchaudio.load(path)

    # Convert to mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(
            dim=0,
            keepdim=True
        )

    # Resample to 16 kHz
    if sr != TARGET_SR:
        waveform = torchaudio.functional.resample(
            waveform,
            sr,
            TARGET_SR
        )

    # Exactly 2 seconds
    if waveform.shape[1] > TARGET_LEN:

        waveform = waveform[:, :TARGET_LEN]

    elif waveform.shape[1] < TARGET_LEN:

        waveform = F.pad(
            waveform,
            (0, TARGET_LEN - waveform.shape[1])
        )

    # Same normalization used during training
    max_val = waveform.abs().max()

    if max_val > 0:
        waveform = waveform / max_val

    return waveform


def predict(path):

    print("\nLoading audio...")
    print(f"File: {path}")

    waveform = preprocess_audio(path)

    print(
        f"Input shape: {tuple(waveform.shape)}"
    )

    model = E4MultiScaleCNN().to(DEVICE)

    checkpoint = torch.load(
        "checkpoints/best_e4.pt",
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    with torch.no_grad():

        waveform = waveform.to(DEVICE)

        logits = model(
            waveform
        )

        probability = torch.sigmoid(
            logits
        ).item()

    prediction = (
        "FAKE"
        if probability >= THRESHOLD
        else "REAL"
    )

    print("\n" + "=" * 50)
    print("VYOM-AI AUDIO DEEPFAKE DETECTION")
    print("=" * 50)

    print(
        f"Fake Probability : {probability:.4f}"
    )

    print(
        f"Real Probability : {1 - probability:.4f}"
    )

    print(
        f"Threshold        : {THRESHOLD:.2f}"
    )

    print(
        f"Prediction       : {prediction}"
    )

    print("=" * 50)


if __name__ == "__main__":

    if len(sys.argv) != 2:

        print(
            "Usage: python src/predict_e4.py <audio.wav>"
        )

        sys.exit(1)

    predict(sys.argv[1])