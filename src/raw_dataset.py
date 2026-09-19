import pandas as pd
import torch
import torchaudio
from torch.utils.data import Dataset


class RawWaveFakeDataset(Dataset):

    def __init__(
        self,
        csv_file,
        sample_rate=16000,
        duration=2
    ):
        self.df = pd.read_csv(csv_file)

        self.sample_rate = sample_rate
        self.num_samples = sample_rate * duration

    def __len__(self):
        return len(self.df)

    def load_audio(self, path):

        waveform, sr = torchaudio.load(path)

        # Mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(
                dim=0,
                keepdim=True
            )

        # Resample
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(
                waveform,
                sr,
                self.sample_rate
            )

        # Exactly 2 seconds
        if waveform.shape[1] > self.num_samples:

            waveform = waveform[:, :self.num_samples]

        elif waveform.shape[1] < self.num_samples:

            padding = self.num_samples - waveform.shape[1]

            waveform = torch.nn.functional.pad(
                waveform,
                (0, padding)
            )

        # Per-audio normalization
        waveform = waveform / (
            waveform.abs().max() + 1e-8
        )

        return waveform

    def __getitem__(self, index):

        row = self.df.iloc[index]

        waveform = self.load_audio(
            row["filepath"]
        )

        label = torch.tensor(
            row["label"],
            dtype=torch.float32
        )

        return waveform, label