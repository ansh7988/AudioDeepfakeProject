import os
import torchaudio
import numpy as np

REAL_DIR = r"E:\AudioDeepfakeProject\external_dataset\real"
FAKE_DIR = r"E:\AudioDeepfakeProject\external_dataset\fake"


def analyze(directory, label):
    print(f"\n===== {label} =====")

    files = sorted([
        f for f in os.listdir(directory)
        if f.lower().endswith((".ogg", ".mp3", ".wav", ".flac", ".m4a"))
    ])

    sample_rates = []
    channels = []
    durations = []
    rms_values = []

    for filename in files:
        path = os.path.join(directory, filename)

        waveform, sr = torchaudio.load(path)

        duration = waveform.shape[1] / sr
        rms = torch_rms(waveform)

        sample_rates.append(sr)
        channels.append(waveform.shape[0])
        durations.append(duration)
        rms_values.append(rms)

    print(f"Files          : {len(files)}")
    print(f"Sample rates   : {sorted(set(sample_rates))}")
    print(f"Channels       : {sorted(set(channels))}")
    print(f"Duration min   : {min(durations):.2f}s")
    print(f"Duration max   : {max(durations):.2f}s")
    print(f"Duration mean  : {np.mean(durations):.2f}s")
    print(f"RMS min        : {min(rms_values):.5f}")
    print(f"RMS max        : {max(rms_values):.5f}")
    print(f"RMS mean       : {np.mean(rms_values):.5f}")


def torch_rms(waveform):
    return float((waveform ** 2).mean().sqrt())


analyze(REAL_DIR, "REAL")
analyze(FAKE_DIR, "FAKE")