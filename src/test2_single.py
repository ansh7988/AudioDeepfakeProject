# src/jury_demo.py

import sys
from pathlib import Path

import torch
import torchaudio
import torch.nn.functional as F

# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

ROOT = Path(r"E:\AudioDeepfakeProject")

MODEL_PATH = ROOT / "checkpoints" / "best_e4_gan_final_v2.pt"

# ---------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------

TARGET_SR = 16000
CHUNK_SECONDS = 2
CHUNK_SAMPLES = TARGET_SR * CHUNK_SECONDS

THRESHOLD = 0.26

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------
# MODEL
# ---------------------------------------------------------

from e4_model import E4MultiScaleCNN


def load_model():

    model = E4MultiScaleCNN().to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]

        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]

        else:
            state_dict = checkpoint

    else:
        state_dict = checkpoint

    # Remove DataParallel prefix if present
    cleaned_state_dict = {}

    for key, value in state_dict.items():

        if key.startswith("module."):
            key = key[7:]

        cleaned_state_dict[key] = value

    model.load_state_dict(cleaned_state_dict)

    model.eval()

    return model


# ---------------------------------------------------------
# AUDIO LOADING
# ---------------------------------------------------------

def load_audio(path):

    try:

        waveform, sr = torchaudio.load(str(path))

    except Exception as e:

        print("\n[!] torchaudio failed.")
        print("[!] Trying FFmpeg fallback...")

        import subprocess
        import tempfile
        import os

        with tempfile.TemporaryDirectory() as temp_dir:

            wav_path = os.path.join(temp_dir, "converted.wav")

            command = [
                "ffmpeg",
                "-y",
                "-i",
                str(path),
                "-ac", "1",
                "-ar", str(TARGET_SR),
                "-f", "wav",
                wav_path
            ]

            result = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )

            if result.returncode != 0:
                raise RuntimeError(
                    "FFmpeg failed to decode this audio file."
                )

            waveform, sr = torchaudio.load(wav_path)

    # -----------------------------------------------------
    # MONO
    # -----------------------------------------------------

    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # -----------------------------------------------------
    # RESAMPLE
    # -----------------------------------------------------

    if sr != TARGET_SR:

        resampler = torchaudio.transforms.Resample(
            orig_freq=sr,
            new_freq=TARGET_SR
        )

        waveform = resampler(waveform)

    # -----------------------------------------------------
    # WHOLE RECORDING PEAK NORMALIZATION
    # -----------------------------------------------------

    peak = waveform.abs().max()

    if peak > 0:
        waveform = waveform / peak

    return waveform


# ---------------------------------------------------------
# CHUNKING
# ---------------------------------------------------------

def make_chunks(waveform):

    total_samples = waveform.shape[1]

    chunks = []

    for start in range(
        0,
        total_samples,
        CHUNK_SAMPLES
    ):

        end = start + CHUNK_SAMPLES

        chunk = waveform[:, start:end]

        # Pad final chunk
        if chunk.shape[1] < CHUNK_SAMPLES:

            pad_length = CHUNK_SAMPLES - chunk.shape[1]

            chunk = F.pad(
                chunk,
                (0, pad_length)
            )

        chunks.append(chunk)

    return chunks


# ---------------------------------------------------------
# MODEL INFERENCE
# ---------------------------------------------------------

@torch.no_grad()
def predict_chunks(model, chunks):

    probabilities = []

    for chunk in chunks:

        # [1, 1, 32000]
        x = chunk.unsqueeze(0).to(DEVICE)

        logits = model(x)

        probability = torch.sigmoid(logits).item()

        probabilities.append(probability)

    return probabilities


# ---------------------------------------------------------
# AGGREGATION
# ---------------------------------------------------------

def calculate_aggregations(probabilities):

    probs = sorted(probabilities, reverse=True)

    mean_score = sum(probs) / len(probs)

    median_score = probs[len(probs) // 2]

    top3_score = sum(
        probs[:min(3, len(probs))]
    ) / min(3, len(probs))

    top5_score = sum(
        probs[:min(5, len(probs))]
    ) / min(5, len(probs))

    max_score = max(probs)

    return {
        "Mean": mean_score,
        "Median": median_score,
        "Top-3 Mean": top3_score,
        "Top-5 Mean": top5_score,
        "Max": max_score
    }


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    if len(sys.argv) < 2:

        print(
            "\nUsage:\n"
            "python src\\jury_demo.py \"PATH_TO_AUDIO\"\n"
        )

        return

    audio_path = Path(sys.argv[1])

    if not audio_path.exists():

        print("\nERROR: Audio file not found.")
        print(audio_path)

        return

    print("\n" + "=" * 65)
    print("          VYOM-AI — JURY DEMO MODE")
    print("=" * 65)

    print(f"\nAudio  : {audio_path.name}")
    print(f"Model  : {MODEL_PATH.name}")
    print(f"Device : {DEVICE}")
    print(f"Threshold : {THRESHOLD}")

    # -----------------------------------------------------
    # LOAD MODEL
    # -----------------------------------------------------

    print("\nLoading E4 V2 model...")

    model = load_model()

    print("Model loaded successfully.")

    # -----------------------------------------------------
    # LOAD AUDIO
    # -----------------------------------------------------

    print("\nProcessing audio...")

    waveform = load_audio(audio_path)

    duration = waveform.shape[1] / TARGET_SR

    print(f"Duration : {duration:.2f} sec")
    print(f"Sample Rate : {TARGET_SR} Hz")

    # -----------------------------------------------------
    # CHUNKS
    # -----------------------------------------------------

    chunks = make_chunks(waveform)

    print(f"Chunks : {len(chunks)}")

    # -----------------------------------------------------
    # PREDICTION
    # -----------------------------------------------------

    probabilities = predict_chunks(
        model,
        chunks
    )

    # -----------------------------------------------------
    # CHUNK RESULTS
    # -----------------------------------------------------

    print("\n" + "-" * 65)
    print("CHUNK-LEVEL P(fake)")
    print("-" * 65)

    for i, p in enumerate(probabilities, start=1):

        print(
            f"Chunk {i:02d} : "
            f"{p:.4f} "
            f"({p * 100:.2f}%)"
        )

    # -----------------------------------------------------
    # AGGREGATIONS
    # -----------------------------------------------------

    results = calculate_aggregations(
        probabilities
    )

    print("\n" + "-" * 65)
    print("RECORDING-LEVEL ANALYSIS")
    print("-" * 65)

    for name, score in results.items():

        print(
            f"{name:<12} : "
            f"{score:.4f} "
            f"({score * 100:.2f}%)"
        )

    # -----------------------------------------------------
    # OFFICIAL V2 RESULT
    # -----------------------------------------------------

    official_score = results["Mean"]

    official_prediction = (
        "FAKE"
        if official_score >= THRESHOLD
        else "REAL"
    )

    print("\n" + "=" * 65)
    print("OFFICIAL V2 DECISION")
    print("=" * 65)

    print(
        f"Mean P(fake) : "
        f"{official_score:.4f}"
    )

    print(
        f"Threshold    : "
        f"{THRESHOLD:.2f}"
    )

    print(
        f"\n>>> RESULT: {official_prediction}"
    )

    # -----------------------------------------------------
    # DIAGNOSTIC INFORMATION
    # -----------------------------------------------------

    top_chunks = sorted(
        enumerate(probabilities, start=1),
        key=lambda x: x[1],
        reverse=True
    )[:3]

    print("\n" + "-" * 65)
    print("TOP SUSPICIOUS CHUNKS")
    print("-" * 65)

    for rank, (chunk_id, score) in enumerate(
        top_chunks,
        start=1
    ):

        print(
            f"{rank}. Chunk {chunk_id:02d} "
            f"-> P(fake) = {score:.4f}"
        )

    print("\n" + "=" * 65)
    print("NOTE")
    print("=" * 65)

    print(
        "Mean score is the official V2 recording-level "
        "decision signal."
    )

    print(
        "Top-3 / Top-5 / Max are diagnostic signals "
        "for investigating suspicious segments."
    )

    print("=" * 65)


if __name__ == "__main__":
    main()