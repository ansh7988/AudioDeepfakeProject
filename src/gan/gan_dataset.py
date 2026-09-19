import os
import torch
import torchaudio
import pandas as pd
from torch.utils.data import Dataset


TARGET_SR = 16000
TARGET_LENGTH = 32000


class GANDataset(Dataset):
    """
    Dataset for GAN training.

    IMPORTANT:
    Only use results/train.csv for GAN training.
    Validation and test data must remain untouched.
    """

    def __init__(self, csv_path):
        self.csv_path = csv_path

        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f"CSV file not found: {csv_path}"
            )

        self.df = pd.read_csv(csv_path)

        if len(self.df) == 0:
            raise ValueError(
                f"Dataset is empty: {csv_path}"
            )

        # ----------------------------------------------------
        # Detect audio path column
        # ----------------------------------------------------
        possible_audio_columns = [
            "path",
            "audio_path",
            "filepath",
            "file_path",
            "filename"
        ]

        self.audio_column = None

        for column in possible_audio_columns:
            if column in self.df.columns:
                self.audio_column = column
                break

        if self.audio_column is None:
            raise ValueError(
                "Could not find audio path column. "
                f"Available columns: {list(self.df.columns)}"
            )

        # ----------------------------------------------------
        # Detect label column
        # ----------------------------------------------------
        possible_label_columns = [
            "label",
            "target",
            "class"
        ]

        self.label_column = None

        for column in possible_label_columns:
            if column in self.df.columns:
                self.label_column = column
                break

        if self.label_column is None:
            raise ValueError(
                "Could not find label column. "
                f"Available columns: {list(self.df.columns)}"
            )

        print(f"Loaded GAN dataset: {csv_path}")
        print(f"Samples: {len(self.df)}")
        print(f"Audio column: {self.audio_column}")
        print(f"Label column: {self.label_column}")

    def __len__(self):
        return len(self.df)

    def _load_audio(self, audio_path):

        if not os.path.exists(audio_path):
            raise FileNotFoundError(
                f"Audio file not found: {audio_path}"
            )

        waveform, sample_rate = torchaudio.load(audio_path)

        # ----------------------------------------------------
        # Convert stereo/multi-channel -> mono
        # ----------------------------------------------------
        if waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # ----------------------------------------------------
        # Resample to 16 kHz
        # ----------------------------------------------------
        if sample_rate != TARGET_SR:
            resampler = torchaudio.transforms.Resample(
                orig_freq=sample_rate,
                new_freq=TARGET_SR
            )

            waveform = resampler(waveform)

        # ----------------------------------------------------
        # Exactly 32000 samples = 2 seconds
        # ----------------------------------------------------
        current_length = waveform.size(-1)

        if current_length > TARGET_LENGTH:
            waveform = waveform[..., :TARGET_LENGTH]

        elif current_length < TARGET_LENGTH:
            padding = TARGET_LENGTH - current_length

            waveform = torch.nn.functional.pad(
                waveform,
                (0, padding)
            )

        # ----------------------------------------------------
        # Per-audio normalization
        # ----------------------------------------------------
        max_value = waveform.abs().max()

        if max_value > 0:
            waveform = waveform / max_value

        return waveform

    def _convert_label(self, label):

        # Already numeric
        if isinstance(label, (int, float)):
            return int(label)

        label = str(label).strip().lower()

        # Common REAL labels
        if label in [
            "real",
            "bonafide",
            "bona-fide",
            "genuine",
            "human",
            "0"
        ]:
            return 0

        # Common FAKE labels
        if label in [
            "fake",
            "spoof",
            "deepfake",
            "synthetic",
            "generated",
            "1"
        ]:
            return 1

        raise ValueError(
            f"Unknown label: {label}"
        )

    def __getitem__(self, index):

        row = self.df.iloc[index]

        audio_path = str(
            row[self.audio_column]
        )

        label = self._convert_label(
            row[self.label_column]
        )

        waveform = self._load_audio(audio_path)

        return waveform.float(), torch.tensor(
            label,
            dtype=torch.long
        )