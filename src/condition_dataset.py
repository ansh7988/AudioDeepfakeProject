import pandas as pd
import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset

TARGET_SR = 16000
TARGET_LEN = 32000


class ConditionDataset(Dataset):

    def __init__(self, csv_path):
        self.df = pd.read_csv(csv_path)

    def load_audio(self, path):
        waveform, sr = torchaudio.load(path)

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        if sr != TARGET_SR:
            waveform = torchaudio.functional.resample(
                waveform, sr, TARGET_SR
            )

        if waveform.shape[1] > TARGET_LEN:
            waveform = waveform[:, :TARGET_LEN]

        elif waveform.shape[1] < TARGET_LEN:
            waveform = F.pad(
                waveform,
                (0, TARGET_LEN - waveform.shape[1])
            )

        return waveform

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        waveform = self.load_audio(row["filepath"])

        max_val = waveform.abs().max()

        if max_val > 0:
            waveform = waveform / max_val

        label = torch.tensor(
            float(row["label"]),
            dtype=torch.float32
        )

        # 1.5x weight for BG-dominant samples
        if row["condition"] == "bg_dominant":
            weight = 1.5
        else:
            weight = 1.0

        weight = torch.tensor(
            weight,
            dtype=torch.float32
        )

        return waveform, label, weight

    def __len__(self):
        return len(self.df)