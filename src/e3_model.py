import torch
import torch.nn as nn


class E3RawBiGRUAttention(nn.Module):

    def __init__(self):

        super().__init__()

        # =========================
        # CNN FEATURE EXTRACTOR
        # =========================

        self.cnn = nn.Sequential(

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
            nn.ReLU()
        )

        # =========================
        # BIDIRECTIONAL GRU
        # =========================

        self.bigru = nn.GRU(
            input_size=256,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        # BiGRU output = 128 * 2 = 256

        # =========================
        # ATTENTION
        # =========================

        self.attention = nn.Sequential(

            nn.Linear(256, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

        # =========================
        # CLASSIFIER
        # =========================

        self.classifier = nn.Sequential(

            nn.Linear(256, 128),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(128, 1)
        )


    def forward(self, x):

        # x:
        # [Batch, 1, 32000]

        x = self.cnn(x)

        # [Batch, 256, Time]

        # Convert to sequence format
        x = x.transpose(1, 2)

        # [Batch, Time, 256]

        x, _ = self.bigru(x)

        # [Batch, Time, 256]

        # =========================
        # ATTENTION WEIGHTS
        # =========================

        scores = self.attention(x)

        # [Batch, Time, 1]

        weights = torch.softmax(
            scores,
            dim=1
        )

        # =========================
        # WEIGHTED FEATURE SUM
        # =========================

        context = torch.sum(
            weights * x,
            dim=1
        )

        # [Batch, 256]

        output = self.classifier(context)

        return output.squeeze(1)