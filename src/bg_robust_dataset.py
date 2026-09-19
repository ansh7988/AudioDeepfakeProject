import random
import pandas as pd
import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset

TARGET_SR = 16000
TARGET_LEN = 32000


class BGRobustDataset(Dataset):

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
            waveform = F.pad(
                waveform,
                (0, TARGET_LEN - waveform.shape[1])
            )

        return waveform

    def augment_general(self, waveform):

        # Random gain
        if random.random() < 0.4:
            gain = random.uniform(0.8, 1.2)
            waveform = waveform * gain

        # Very mild Gaussian noise
        if random.random() < 0.3:
            noise_level = random.uniform(0.0005, 0.003)
            waveform = waveform + (
                torch.randn_like(waveform) * noise_level
            )

        # Small zero-padded time shift
        if random.random() < 0.3:

            shift = random.randint(-1200, 1200)

            if shift > 0:
                waveform = F.pad(
                    waveform[:, :-shift],
                    (shift, 0)
                )

            elif shift < 0:
                shift = abs(shift)

                waveform = F.pad(
                    waveform[:, shift:],
                    (0, shift)
                )

        return waveform

    def augment_bg_dominant(self, waveform):

        # -----------------------------------
        # 1. Random gain
        # -----------------------------------

        if random.random() < 0.6:
            gain = random.uniform(0.65, 1.35)
            waveform = waveform * gain

        # -----------------------------------
        # 2. Stronger but still mild noise
        # -----------------------------------

        if random.random() < 0.5:

            noise_level = random.uniform(
                0.001,
                0.006
            )

            noise = torch.randn_like(waveform)

            waveform = waveform + (
                noise * noise_level
            )

        # -----------------------------------
        # 3. Random time masking
        # -----------------------------------

        if random.random() < 0.35:

            mask_length = random.randint(
                400,
                1600
            )

            start = random.randint(
                0,
                TARGET_LEN - mask_length
            )

            waveform[:, start:start + mask_length] *= 0.1

        # -----------------------------------
        # 4. Random amplitude variation
        # -----------------------------------

        if random.random() < 0.35:

            segment_length = random.randint(
                4000,
                10000
            )

            start = random.randint(
                0,
                TARGET_LEN - segment_length
            )

            scale = random.uniform(
                0.65,
                1.15
            )

            waveform[
                :,
                start:start + segment_length
            ] *= scale

        # -----------------------------------
        # 5. Small time shift
        # -----------------------------------

        if random.random() < 0.3:

            shift = random.randint(
                -1600,
                1600
            )

            if shift > 0:

                waveform = F.pad(
                    waveform[:, :-shift],
                    (shift, 0)
                )

            elif shift < 0:

                shift = abs(shift)

                waveform = F.pad(
                    waveform[:, shift:],
                    (0, shift)
                )

        return waveform

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        waveform = self.load_audio(
            row["filepath"]
        )

        condition = row["condition"]

        if self.augment:

            if condition == "bg_dominant":
                waveform = self.augment_bg_dominant(
                    waveform
                )

            else:
                waveform = self.augment_general(
                    waveform
                )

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