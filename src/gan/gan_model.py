import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


# ============================================================
# Conditional Residual Generator
# ============================================================
class ResidualGenerator(nn.Module):
    """
    Generates a small acoustic residual conditioned on:
        1. Original waveform
        2. REAL/FAKE class label
        3. Random noise

    Final generated waveform will be:

        generated = original + residual_scale * residual
    """

    def __init__(self, noise_dim=64, num_classes=2):
        super().__init__()

        self.noise_dim = noise_dim
        self.num_classes = num_classes

        # Noise + class embedding
        self.noise_proj = nn.Sequential(
            nn.Linear(noise_dim + num_classes, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
        )

        # Waveform encoder
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=15, stride=4, padding=7),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv1d(32, 64, kernel_size=15, stride=4, padding=7),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv1d(64, 128, kernel_size=15, stride=4, padding=7),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Combine waveform features + noise/class features
        self.fusion = nn.Sequential(
            nn.Conv1d(128 + 256, 128, kernel_size=1),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Decode residual
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(
                128, 64,
                kernel_size=16,
                stride=4,
                padding=6
            ),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2, inplace=True),

            nn.ConvTranspose1d(
                64, 32,
                kernel_size=16,
                stride=4,
                padding=6
            ),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2, inplace=True),

            nn.ConvTranspose1d(
                32, 1,
                kernel_size=16,
                stride=4,
                padding=6
            ),

            nn.Tanh()
        )

    def forward(self, waveform, labels, noise):

        # ----------------------------------------------------
        # One-hot class representation
        # ----------------------------------------------------
        class_one_hot = F.one_hot(
            labels,
            num_classes=self.num_classes
        ).float()

        # ----------------------------------------------------
        # Noise + class
        # ----------------------------------------------------
        noise_class = torch.cat(
            [noise, class_one_hot],
            dim=1
        )

        latent = self.noise_proj(noise_class)

        # ----------------------------------------------------
        # Encode waveform
        # ----------------------------------------------------
        encoded = self.encoder(waveform)

        # ----------------------------------------------------
        # Broadcast latent over time
        # ----------------------------------------------------
        latent = latent.unsqueeze(-1)

        latent = latent.expand(
            -1,
            -1,
            encoded.size(-1)
        )

        # ----------------------------------------------------
        # Fuse waveform information + noise information
        # ----------------------------------------------------
        fused = torch.cat(
            [encoded, latent],
            dim=1
        )

        fused = self.fusion(fused)

        # ----------------------------------------------------
        # Generate residual
        # ----------------------------------------------------
        residual = self.decoder(fused)

        # ----------------------------------------------------
        # Guarantee exact waveform length
        # ----------------------------------------------------
        target_length = waveform.size(-1)

        if residual.size(-1) > target_length:
            residual = residual[..., :target_length]

        elif residual.size(-1) < target_length:
            residual = F.pad(
                residual,
                (0, target_length - residual.size(-1))
            )

        return residual


# ============================================================
# Conditional Discriminator
# ============================================================
class ConditionalDiscriminator(nn.Module):
    """
    Determines whether a waveform is real/fake while also
    considering its REAL/FAKE class label.
    """

    def __init__(self, num_classes=2):
        super().__init__()

        self.features = nn.Sequential(
            spectral_norm(
                nn.Conv1d(
                    1, 32,
                    kernel_size=25,
                    stride=4,
                    padding=12
                )
            ),
            nn.LeakyReLU(0.2, inplace=True),

            spectral_norm(
                nn.Conv1d(
                    32, 64,
                    kernel_size=25,
                    stride=4,
                    padding=12
                )
            ),
            nn.LeakyReLU(0.2, inplace=True),

            spectral_norm(
                nn.Conv1d(
                    64, 128,
                    kernel_size=25,
                    stride=4,
                    padding=12
                )
            ),
            nn.LeakyReLU(0.2, inplace=True),

            spectral_norm(
                nn.Conv1d(
                    128, 256,
                    kernel_size=25,
                    stride=4,
                    padding=12
                )
            ),
            nn.LeakyReLU(0.2, inplace=True),

            nn.AdaptiveAvgPool1d(1)
        )

        # Class embedding
        self.class_embedding = nn.Embedding(
            num_classes,
            256
        )

        # Final unconditional score
        self.fc = spectral_norm(
            nn.Linear(256, 1)
        )

    def forward(self, waveform, labels):

        # ----------------------------------------------------
        # Extract waveform features
        # ----------------------------------------------------
        features = self.features(waveform)

        features = features.squeeze(-1)

        # ----------------------------------------------------
        # Class embedding
        # ----------------------------------------------------
        class_features = self.class_embedding(labels)

        # ----------------------------------------------------
        # Projection discriminator
        # ----------------------------------------------------
        score = self.fc(features)

        projection = torch.sum(
            features * class_features,
            dim=1,
            keepdim=True
        )

        return score + projection