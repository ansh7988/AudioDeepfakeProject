import torch
import torchaudio
import pandas as pd
import torch.nn.functional as F
from torch.utils.data import Dataset


SR = 16000
DURATION = 2
NUM_SAMPLES = SR * DURATION


class FusionWaveFakeDataset(Dataset):

    def __init__(self, csv_file):

        self.data = pd.read_csv(csv_file)

        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=SR,
            n_fft=1024,
            hop_length=256,
            n_mels=64,
            power=2.0
        )

        self.db_transform = torchaudio.transforms.AmplitudeToDB(
            stype="power",
            top_db=80
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        row = self.data.iloc[idx]

        waveform, sample_rate = torchaudio.load(
            row["filepath"]
        )

        # Mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Resample
        if sample_rate != SR:
            waveform = torchaudio.functional.resample(
                waveform,
                sample_rate,
                SR
            )

        # Exactly 2 seconds
        if waveform.shape[1] > NUM_SAMPLES:
            waveform = waveform[:, :NUM_SAMPLES]

        elif waveform.shape[1] < NUM_SAMPLES:
            waveform = F.pad(
                waveform,
                (0, NUM_SAMPLES - waveform.shape[1])
            )

        # -------------------------
        # RAW WAVEFORM
        # -------------------------

        max_val = waveform.abs().max()

        if max_val > 0:
            raw = waveform / max_val
        else:
            raw = waveform

        # -------------------------
        # LOG-MEL
        # -------------------------

        mel = self.mel_transform(waveform)

        mel = self.db_transform(mel)

        # Per-sample normalization
        mel = (
            mel - mel.mean()
        ) / (
            mel.std() + 1e-8
        )

        label = torch.tensor(
            row["label"],
            dtype=torch.float32
        )

        return raw, mel, label