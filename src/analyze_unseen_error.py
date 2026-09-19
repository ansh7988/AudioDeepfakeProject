import os
import numpy as np
import torch
import torchaudio

from e4_model import E4MultiScaleCNN


# ============================================================
# CONFIG
# ============================================================

BASE_DIR = r"E:\AudioDeepfakeProject"

TEST_DIR = os.path.join(
    BASE_DIR,
    "external_unseen_split",
    "test"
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


# ============================================================
# AUDIO
# ============================================================

def load_audio(path):

    waveform, sr = torchaudio.load(path)

    original_sr = sr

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

    return waveform, original_sr


# ============================================================
# FEATURES
# ============================================================

def rms(x):

    return torch.sqrt(
        torch.mean(x ** 2)
    ).item()


def peak(x):

    return x.abs().max().item()


def zero_crossing_rate(x):

    return (
        torch.mean(
            torch.abs(
                torch.diff(
                    torch.sign(x)
                )
            )
        ).item() / 2
    )


def make_chunks(waveform):

    chunks = []

    for start in range(
        0,
        waveform.shape[0],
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
# MODEL
# ============================================================

model = E4MultiScaleCNN().to(DEVICE)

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

    model.load_state_dict(checkpoint)

model.eval()


# ============================================================
# FILES TO ANALYZE
# ============================================================

files = [
    "F01.mp3",
    "F09.mp3",
    "F19.mp3",
    "F26.mp3",
    "F28.mp3"
]


print("=" * 75)
print("UNSEEN FAKE ERROR ANALYSIS")
print("=" * 75)

print("Checkpoint:", CHECKPOINT)
print("Device    :", DEVICE)


# ============================================================
# ANALYSIS
# ============================================================

for filename in files:

    path = os.path.join(
        TEST_DIR,
        "fake",
        filename
    )

    if not os.path.exists(path):

        print(
            f"\nWARNING: {filename} not found."
        )

        continue

    waveform, original_sr = load_audio(path)

    duration = (
        waveform.shape[0] /
        SAMPLE_RATE
    )

    audio_rms = rms(waveform)
    audio_peak = peak(waveform)
    zcr = zero_crossing_rate(waveform)

    chunks = make_chunks(waveform)

    chunk_probs = []

    with torch.no_grad():

        for i, chunk in enumerate(chunks):

            # Same preprocessing used by evaluation
            peak_value = chunk.abs().max()

            if peak_value > 0:
                chunk = chunk / peak_value

            x = chunk.reshape(
                1,
                1,
                NUM_SAMPLES
            ).to(DEVICE)

            logits = model(x)

            prob = torch.sigmoid(
                logits
            ).item()

            chunk_probs.append(prob)

    recording_prob = float(
        np.mean(chunk_probs)
    )

    print("\n" + "-" * 75)

    print(f"FILE           : {filename}")
    print(f"Original SR    : {original_sr} Hz")
    print(f"Duration       : {duration:.2f} sec")
    print(f"RMS            : {audio_rms:.6f}")
    print(f"Peak           : {audio_peak:.6f}")
    print(f"ZCR            : {zcr:.6f}")
    print(f"Chunks         : {len(chunks)}")

    print("\nChunk P(fake):")

    for i, prob in enumerate(chunk_probs):

        print(
            f"  Chunk {i + 1:02d}: {prob:.4f}"
        )

    print(
        f"\nMEAN P(fake)   : {recording_prob:.4f}"
    )

    print(
        f"Prediction     : "
        f"{'FAKE' if recording_prob >= 0.5 else 'REAL'}"
    )


print("\n" + "=" * 75)
print("ANALYSIS COMPLETE")
print("=" * 75)