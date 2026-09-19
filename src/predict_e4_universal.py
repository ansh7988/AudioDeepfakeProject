import sys
import os
import torch
import torch.nn.functional as F
import torchaudio
from pydub import AudioSegment

from e4_model import E4MultiScaleCNN


# =========================
# CONFIG
# =========================

TARGET_SR = 16000
CHUNK_SECONDS = 2
TARGET_LEN = TARGET_SR * CHUNK_SECONDS

THRESHOLD = 0.44

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "checkpoints/best_e4.pt"


# =========================
# LOAD AUDIO
# =========================

def load_audio(path):

    print("\n[1/4] Loading audio...")

    # Convert ANY supported format to WAV temporarily
    audio = AudioSegment.from_file(path)

    print(f"      Original format : {os.path.splitext(path)[1]}")
    print(f"      Duration        : {len(audio) / 1000:.2f} sec")
    print(f"      Channels        : {audio.channels}")
    print(f"      Sample rate     : {audio.frame_rate} Hz")

    # Convert to mono + 16 kHz
    audio = audio.set_channels(1)
    audio = audio.set_frame_rate(TARGET_SR)

    # Export temporary WAV
    temp_wav = "temp_inference.wav"
    audio.export(temp_wav, format="wav")

    waveform, sr = torchaudio.load(temp_wav)

    # Remove temporary file
    os.remove(temp_wav)

    return waveform, sr


# =========================
# PREPROCESS
# =========================

def preprocess_audio(waveform):

    print("[2/4] Preprocessing...")

    # Mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample safety
    if waveform.shape[1] != TARGET_LEN:

        if waveform.shape[1] > TARGET_LEN:
            waveform = waveform[:, :TARGET_LEN]

        else:
            waveform = F.pad(
                waveform,
                (0, TARGET_LEN - waveform.shape[1])
            )

    # Same normalization used during E4 training
    max_val = waveform.abs().max()

    if max_val > 0:
        waveform = waveform / max_val

    return waveform


# =========================
# LOAD MODEL
# =========================

def load_model():

    print("[3/4] Loading E4 model...")

    model = E4MultiScaleCNN().to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model


# =========================
# PREDICT ONE CHUNK
# =========================
def predict_chunk(model, waveform):

    waveform = preprocess_audio(waveform)

    # Add batch dimension
    # [1, 32000] -> [1, 1, 32000]
    waveform = waveform.unsqueeze(0)

    waveform = waveform.to(DEVICE)

    with torch.no_grad():

        logits = model(waveform)

        probability = torch.sigmoid(logits).item()

    return probability


# =========================
# MAIN
# =========================

def predict_file(path):

    waveform, sr = load_audio(path)

    total_samples = waveform.shape[1]

    chunk_size = TARGET_LEN

    probabilities = []

    print("[4/4] Running E4 predictions...")
    print()

    # Process 2-second chunks
    for start in range(0, total_samples, chunk_size):

        chunk = waveform[:, start:start + chunk_size]

        probability = predict_chunk(
            model,
            chunk
        )

        probabilities.append(probability)

    # =========================
    # AGGREGATION
    # =========================

    fake_count = sum(
        p >= THRESHOLD
        for p in probabilities
    )

    real_count = len(probabilities) - fake_count

    average_probability = sum(probabilities) / len(probabilities)

    fake_ratio = fake_count / len(probabilities)

    # Final decision
    final_prediction = (
        "FAKE"
        if average_probability >= THRESHOLD
        else "REAL"
    )

    # =========================
    # RESULT
    # =========================

    print()
    print("=" * 55)
    print("        VYOM-AI AUDIO DEEPFAKE DETECTION")
    print("=" * 55)

    print(f"File                  : {os.path.basename(path)}")
    print(f"Duration              : {total_samples / sr:.2f} sec")
    print(f"Total 2-sec chunks    : {len(probabilities)}")

    print()
    print(f"REAL chunks           : {real_count}")
    print(f"FAKE chunks           : {fake_count}")

    print()
    print(f"Average Fake Prob.    : {average_probability:.4f}")
    print(f"Fake Chunk Ratio      : {fake_ratio:.2%}")

    print()
    print(f"Threshold             : {THRESHOLD:.2f}")
    print(f"FINAL PREDICTION      : {final_prediction}")

    print("=" * 55)


# =========================
# ENTRY POINT
# =========================

if __name__ == "__main__":

    if len(sys.argv) != 2:

        print()
        print("Usage:")
        print(
            'python src/predict_e4_universal.py "audio_file"'
        )
        print()

        sys.exit(1)

    audio_path = sys.argv[1]

    if not os.path.exists(audio_path):

        print(f"\nERROR: File not found:\n{audio_path}")

        sys.exit(1)

    model = load_model()

    predict_file(audio_path)