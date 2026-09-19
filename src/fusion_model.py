import torch
import torch.nn as nn


# =========================================
# RAW AUDIO CNN
# =========================================

class RawBranch(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv1d(
                1, 32,
                kernel_size=80,
                stride=4
            ),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(4),

            nn.Conv1d(
                32, 64,
                kernel_size=25,
                stride=2
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(4),

            nn.Conv1d(
                64, 128,
                kernel_size=11,
                stride=2
            ),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(4),

            nn.Conv1d(
                128, 256,
                kernel_size=5,
                stride=2
            ),
            nn.BatchNorm1d(256),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1)
        )

    def forward(self, x):

        x = self.features(x)

        return x.squeeze(-1)


# =========================================
# LOG-MEL CNN
# =========================================

class MelBranch(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(
                1, 32,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                32, 64,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                64, 128,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((1, 1))
        )

    def forward(self, x):

        x = self.features(x)

        return x.flatten(1)


# =========================================
# FUSION MODEL
# =========================================

class FusionCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.raw_branch = RawBranch()

        self.mel_branch = MelBranch()

        self.classifier = nn.Sequential(

            nn.Linear(256 + 128, 128),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(128, 1)
        )

    def forward(self, raw, mel):

        raw_features = self.raw_branch(raw)

        mel_features = self.mel_branch(mel)

        # Feature fusion
        fused = torch.cat(
            [raw_features, mel_features],
            dim=1
        )

        output = self.classifier(fused)

        return output.squeeze(1)