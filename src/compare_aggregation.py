import os
import sys
import torch
import torchaudio
import torch.nn.functional as F

# ============================================================
# SETTINGS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "checkpoints",
    "best_e4_gan_final.pt"
)

SRC_DIR = os.path.join(BASE_DIR, "src")
sys.path.insert(0, SRC_DIR)

from e4_model import E4MultiScaleCNN

TARGET_SR = 16000
CHUNK_SAMPLES = 32000

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ============================================================
# CHECK AUDIO ARGUMENTS
# ============================================================

if len(sys.argv) < 2:
    print(
        'Usage:\n'
        'python src\\compare_aggregation.py "audio1.wav" "audio2.wav"'
    )
    sys.exit(1)

audio_files = sys.argv[1:]

# ============================================================
# LOAD MODEL ONCE
# ============================================================

print(f"Device: {DEVICE}")
print("Loading final model...")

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

model.load_state_dict(state_dict)
model.eval()

print("Final model loaded.\n")


# ============================================================
# GET CHUNK PROBABILITIES
# ============================================================

def get_chunk_probabilities(audio_path):

    waveform, sr = torchaudio.load(audio_path)

    # Mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample
    if sr != TARGET_SR:
        resampler = torchaudio.transforms.Resample(
            sr,
            TARGET_SR
        )
        waveform = resampler(waveform)

    # Whole-recording normalization
    peak = waveform.abs().max()

    if peak > 0:
        waveform = waveform / peak

    waveform = waveform.squeeze(0)

    # 2-second chunks
    chunks = []

    for start in range(
        0,
        waveform.shape[0],
        CHUNK_SAMPLES
    ):

        chunk = waveform[
            start:start + CHUNK_SAMPLES
        ]

        if chunk.shape[0] < CHUNK_SAMPLES:
            chunk = F.pad(
                chunk,
                (
                    0,
                    CHUNK_SAMPLES - chunk.shape[0]
                )
            )

        chunks.append(chunk)

    probabilities = []

    with torch.no_grad():

        for chunk in chunks:

            x = chunk.unsqueeze(0).unsqueeze(0)
            x = x.to(DEVICE)

            logits = model(x)

            p_fake = torch.sigmoid(logits).item()

            probabilities.append(p_fake)

    return probabilities


# ============================================================
# AGGREGATION METHODS
# ============================================================

def calculate_scores(probabilities):

    sorted_probs = sorted(
        probabilities,
        reverse=True
    )

    mean_score = sum(probabilities) / len(probabilities)

    median_score = sorted_probs[len(sorted_probs) // 2]

    top3_score = sum(
        sorted_probs[:3]
    ) / min(3, len(sorted_probs))

    top5_score = sum(
        sorted_probs[:5]
    ) / min(5, len(sorted_probs))

    max_score = max(probabilities)

    return {
        "Mean": mean_score,
        "Median": median_score,
        "Top-3 Mean": top3_score,
        "Top-5 Mean": top5_score,
        "Max": max_score
    }


# ============================================================
# PROCESS FILES
# ============================================================

for audio_path in audio_files:

    if not os.path.isfile(audio_path):
        print(f"\nERROR: File not found:")
        print(audio_path)
        continue

    print("=" * 70)
    print(f"FILE: {os.path.basename(audio_path)}")
    print("=" * 70)

    try:

        probabilities = get_chunk_probabilities(
            audio_path
        )

        scores = calculate_scores(
            probabilities
        )

        print(
            f"Chunks       : {len(probabilities)}"
        )

        print(
            f"Mean         : {scores['Mean']:.4f}"
        )

        print(
            f"Median       : {scores['Median']:.4f}"
        )

        print(
            f"Top-3 Mean   : {scores['Top-3 Mean']:.4f}"
        )

        print(
            f"Top-5 Mean   : {scores['Top-5 Mean']:.4f}"
        )

        print(
            f"Max          : {scores['Max']:.4f}"
        )

    except Exception as e:

        print(
            f"\nERROR processing {audio_path}:"
        )
        print(e)


print("\n" + "=" * 70)
print("Aggregation comparison complete.")
print("=" * 70)