import os
import sys
import subprocess
import tempfile

import torch
import torchaudio
import torch.nn.functional as F


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "checkpoints",
    "best_e4_gan_final_v2.pt"
)

SRC_DIR = os.path.join(
    BASE_DIR,
    "src"
)

sys.path.insert(0, SRC_DIR)

from e4_model import E4MultiScaleCNN


# ============================================================
# SETTINGS
# ============================================================

TARGET_SR = 16000

# 2 seconds × 16000 Hz
CHUNK_SAMPLES = 32000

# ============================================================
# V2 LOCKED VALIDATION THRESHOLD
# ============================================================

THRESHOLD = 0.26

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# GET AUDIO PATH
# ============================================================

if len(sys.argv) < 2:

    print("\nUsage:")
    print(
        'python test_single.py "FULL_PATH_TO_AUDIO_FILE"'
    )

    print("\nExample:")
    print(
        'python test_single.py "E:\\Recordings\\sample.m4a"'
    )

    sys.exit(1)


AUDIO_PATH = sys.argv[1]


# ============================================================
# CHECK AUDIO
# ============================================================

if not os.path.isfile(AUDIO_PATH):

    print("\nERROR: Audio file not found:")
    print(AUDIO_PATH)

    sys.exit(1)


# ============================================================
# CHECK MODEL
# ============================================================

if not os.path.isfile(MODEL_PATH):

    print("\nERROR: V2 model not found:")
    print(MODEL_PATH)

    sys.exit(1)


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 65)
print("V2 SINGLE AUDIO TEST")
print("=" * 65)

print(f"Device    : {DEVICE}")
print(f"Model     : {MODEL_PATH}")
print(f"Threshold : {THRESHOLD}")

print("\nLoading model...")

model = E4MultiScaleCNN().to(DEVICE)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)


# ============================================================
# CHECKPOINT FORMAT
# ============================================================

if isinstance(checkpoint, dict):

    if "model_state_dict" in checkpoint:

        state_dict = checkpoint["model_state_dict"]

    elif "state_dict" in checkpoint:

        state_dict = checkpoint["state_dict"]

    else:

        state_dict = checkpoint

else:

    state_dict = checkpoint


# ============================================================
# REMOVE POSSIBLE DataParallel PREFIX
# ============================================================

clean_state_dict = {}

for key, value in state_dict.items():

    if key.startswith("module."):

        key = key[7:]

    clean_state_dict[key] = value


model.load_state_dict(
    clean_state_dict,
    strict=True
)

model.eval()

print("Model loaded successfully.")


# ============================================================
# AUDIO LOADER
# ============================================================

def load_audio(audio_path):

    """
    First tries torchaudio.

    If decoding fails, especially for M4A,
    FFmpeg is used as fallback.

    Returns:
        waveform
        sample_rate
    """

    # --------------------------------------------------------
    # METHOD 1: TORCHAUDIO
    # --------------------------------------------------------

    try:

        waveform, sample_rate = torchaudio.load(
            audio_path
        )

        return waveform, sample_rate

    except Exception as e:

        print(
            "\nTorchaudio could not decode this file."
        )

        print(
            "Trying FFmpeg fallback..."
        )

        print(
            f"Torchaudio error: {e}"
        )


    # --------------------------------------------------------
    # METHOD 2: FFMPEG
    # --------------------------------------------------------

    temp_wav = None

    try:

        with tempfile.NamedTemporaryFile(
            suffix=".wav",
            delete=False
        ) as temp_file:

            temp_wav = temp_file.name


        command = [

            "ffmpeg",

            "-y",

            "-i",
            audio_path,

            "-ac",
            "1",

            "-ar",
            str(TARGET_SR),

            "-sample_fmt",
            "s16",

            temp_wav
        ]


        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )


        if result.returncode != 0:

            print("\nFFmpeg failed.")

            print(result.stderr)

            raise RuntimeError(
                "FFmpeg could not decode the audio."
            )


        waveform, sample_rate = torchaudio.load(
            temp_wav
        )


        return waveform, sample_rate


    except FileNotFoundError:

        raise RuntimeError(
            "\nFFmpeg is not installed or not available "
            "in PATH."
        )


    finally:

        if (
            temp_wav is not None
            and os.path.exists(temp_wav)
        ):

            os.remove(temp_wav)


# ============================================================
# LOAD AUDIO
# ============================================================

print("\n" + "-" * 65)

print(
    f"Loading audio:"
)

print(
    AUDIO_PATH
)

waveform, sample_rate = load_audio(
    AUDIO_PATH
)

print(
    f"Original sample rate : {sample_rate} Hz"
)

print(
    f"Original shape       : {tuple(waveform.shape)}"
)


# ============================================================
# CONVERT TO MONO
# ============================================================

if waveform.shape[0] > 1:

    waveform = waveform.mean(
        dim=0,
        keepdim=True
    )


# ============================================================
# RESAMPLE TO 16 kHz
# ============================================================

if sample_rate != TARGET_SR:

    print(
        f"Resampling "
        f"{sample_rate} Hz -> {TARGET_SR} Hz"
    )

    waveform = torchaudio.functional.resample(
        waveform,
        sample_rate,
        TARGET_SR
    )


# ============================================================
# WHOLE-RECORDING PEAK NORMALIZATION
#
# IMPORTANT:
# Normalize the COMPLETE recording ONCE.
#
# DO NOT normalize individual chunks.
# ============================================================

peak = waveform.abs().max()

if peak > 0:

    waveform = waveform / peak


# ============================================================
# REMOVE CHANNEL DIMENSION
#
# [1, samples] -> [samples]
# ============================================================

waveform = waveform.squeeze(0)


# ============================================================
# SPLIT INTO 2-SECOND CHUNKS
# ============================================================

total_samples = waveform.shape[0]

chunks = []

for start in range(
    0,
    total_samples,
    CHUNK_SAMPLES
):

    chunk = waveform[
        start:start + CHUNK_SAMPLES
    ]


    # --------------------------------------------------------
    # PAD FINAL CHUNK
    # --------------------------------------------------------

    if chunk.shape[0] < CHUNK_SAMPLES:

        chunk = F.pad(
            chunk,
            (
                0,
                CHUNK_SAMPLES - chunk.shape[0]
            )
        )


    chunks.append(chunk)


print(
    f"\nTotal 2-sec chunks : {len(chunks)}"
)


# ============================================================
# MODEL INFERENCE
# ============================================================

chunk_probabilities = []

print("\nRunning V2 inference...\n")


with torch.no_grad():

    for index, chunk in enumerate(chunks):

        # ----------------------------------------------------
        # [32000]
        #     ↓
        # [1, 1, 32000]
        # ----------------------------------------------------

        x = chunk.unsqueeze(0).unsqueeze(0)

        x = x.to(DEVICE)


        # ----------------------------------------------------
        # E4 MODEL
        # ----------------------------------------------------

        logits = model(x)

        # E4 returns [B]
        p_fake = torch.sigmoid(
            logits
        ).item()


        chunk_probabilities.append(
            p_fake
        )


        print(
            f"Chunk "
            f"{index + 1:02d}/"
            f"{len(chunks):02d}"
            f" | P(fake) = "
            f"{p_fake:.4f}"
        )


# ============================================================
# RECORDING-LEVEL AGGREGATION
#
# LOCKED PIPELINE:
# Mean chunk probability
# ============================================================

mean_p_fake = (
    sum(chunk_probabilities)
    /
    len(chunk_probabilities)
)

p_real = 1.0 - mean_p_fake


# ============================================================
# FINAL DECISION
#
# V2 threshold = 0.26
# ============================================================

if mean_p_fake >= THRESHOLD:

    prediction = "FAKE"

else:

    prediction = "REAL"


# ============================================================
# FINAL RESULT
# ============================================================

print("\n")

print("=" * 65)

print("                    FINAL V2 RESULT")

print("=" * 65)

print(
    f"Audio File : "
    f"{os.path.basename(AUDIO_PATH)}"
)

print(
    f"Chunks     : "
    f"{len(chunks)}"
)

print(
    f"P(fake)    : "
    f"{mean_p_fake:.4f} "
    f"({mean_p_fake * 100:.2f}%)"
)

print(
    f"P(real)    : "
    f"{p_real:.4f} "
    f"({p_real * 100:.2f}%)"
)

print(
    f"Threshold  : "
    f"{THRESHOLD:.2f}"
)

print(
    f"Prediction : "
    f"{prediction}"
)

print("=" * 65)