import torch
import torchaudio
import random
import pandas as pd
from torch.utils.data import Dataset

TARGET_SR = 16000
TARGET_LEN = 32000


class AugmentedRawDataset(Dataset):

    def __init__(self, csv_path, augment=False):
        self.df = pd.read_csv(csv_path)
        self.augment = augment

    def load_audio(self, path):
        waveform, sr = torchaudio.load(path)

        # Mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Resample
        if sr != TARGET_SR:
            waveform = torchaudio.functional.resample(
                waveform, sr, TARGET_SR
            )

        # Exactly 2 seconds
        if waveform.shape[1] > TARGET_LEN:
            waveform = waveform[:, :TARGET_LEN]

        elif waveform.shape[1] < TARGET_LEN:
            pad = TARGET_LEN - waveform.shape[1]
            waveform = torch.nn.functional.pad(
                waveform, (0, pad)
            )

        return waveform

    def augment_audio(self, waveform):

        # 1. Random gain
        if random.random() < 0.5:
            gain = random.uniform(0.75, 1.25)
            waveform = waveform * gain

        # 2. Small Gaussian noise
        if random.random() < 0.35:
            noise_level = random.uniform(0.001, 0.005)
            noise = torch.randn_like(waveform) * noise_level
            waveform = waveform + noise

        # 3. Small time shift
        if random.random() < 0.35:

            shift = random.randint(-1600, 1600)

            if shift > 0:
                waveform = torch.nn.functional.pad(
                    waveform[:, :-shift],
                    (shift, 0)
                )

            elif shift < 0:
                shift = abs(shift)

                waveform = torch.nn.functional.pad(
                    waveform[:, shift:],
                    (0, shift)
                )

        # 4. Mild amplitude clipping
        if random.random() < 0.15:
            waveform = torch.clamp(waveform, -0.95, 0.95)

        return waveform

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        waveform = self.load_audio(row["filepath"])

        if self.augment:
            waveform = self.augment_audio(waveform)

        # Per-audio normalization
        max_val = waveform.abs().max()

        if max_val > 0:
            waveform = waveform / max_val

        label = torch.tensor(
            float(row["label"]),
            dtype=torch.float32
        )

        return waveform, label

    def __len__(self):
        return len(self.df)