import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import DataLoader

from gan_dataset import GANDataset
from gan_model import ResidualGenerator, ConditionalDiscriminator


# ============================================================
# CONFIG
# ============================================================

TRAIN_CSV = "../../results/train.csv"
CHECKPOINT_DIR = "../../checkpoints/gan"

BATCH_SIZE = 8
EPOCHS = 20

LR_G = 2e-4
LR_D = 2e-4

NOISE_DIM = 64
NUM_CLASSES = 2

# GAN-2:
# Much lower content preservation pressure than GAN-1
CONTENT_WEIGHT = 2.0
RESIDUAL_WEIGHT = 1.0

# Larger allowed residual
RESIDUAL_SCALE = 0.30

# Small diversity pressure
DIVERSITY_WEIGHT = 1.0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# HINGE LOSS
# ============================================================

def discriminator_loss(real_score, fake_score):

    loss_real = torch.mean(
        F.relu(1.0 - real_score)
    )

    loss_fake = torch.mean(
        F.relu(1.0 + fake_score)
    )

    return loss_real + loss_fake


def generator_loss(fake_score):

    return -torch.mean(fake_score)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("GAN-2 TRAINING")
    print("=" * 70)

    print(f"\nDevice: {DEVICE}")

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    dataset = GANDataset(TRAIN_CSV)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    print(f"Training samples: {len(dataset)}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")

    # --------------------------------------------------------
    # Models
    # --------------------------------------------------------

    generator = ResidualGenerator(
        noise_dim=NOISE_DIM,
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    discriminator = ConditionalDiscriminator(
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    # --------------------------------------------------------
    # Optimizers
    # --------------------------------------------------------

    optimizer_g = torch.optim.Adam(
        generator.parameters(),
        lr=LR_G,
        betas=(0.5, 0.999)
    )

    optimizer_d = torch.optim.Adam(
        discriminator.parameters(),
        lr=LR_D,
        betas=(0.5, 0.999)
    )

    # --------------------------------------------------------
    # Checkpoint directory
    # --------------------------------------------------------

    os.makedirs(
        CHECKPOINT_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    for epoch in range(1, EPOCHS + 1):

        generator.train()
        discriminator.train()

        total_g_loss = 0.0
        total_d_loss = 0.0
        total_content_loss = 0.0
        total_residual_loss = 0.0
        total_diversity_loss = 0.0

        batches = 0

        for waveform, labels in loader:

            waveform = waveform.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            ).long()

            batch_size = waveform.size(0)

            # =================================================
            # 1. TRAIN DISCRIMINATOR
            # =================================================

            noise = torch.randn(
                batch_size,
                NOISE_DIM,
                device=DEVICE
            )

            with torch.no_grad():

                residual = generator(
                    waveform,
                    labels,
                    noise
                )

                generated = (
                    waveform +
                    RESIDUAL_SCALE * residual
                )

                generated = torch.clamp(
                    generated,
                    -1.0,
                    1.0
                )

            real_score = discriminator(
                waveform,
                labels
            )

            fake_score = discriminator(
                generated,
                labels
            )

            d_loss = discriminator_loss(
                real_score,
                fake_score
            )

            optimizer_d.zero_grad(
                set_to_none=True
            )

            d_loss.backward()

            optimizer_d.step()

            # =================================================
            # 2. TRAIN GENERATOR
            # =================================================

            noise_1 = torch.randn(
                batch_size,
                NOISE_DIM,
                device=DEVICE
            )

            noise_2 = torch.randn(
                batch_size,
                NOISE_DIM,
                device=DEVICE
            )

            residual_1 = generator(
                waveform,
                labels,
                noise_1
            )

            residual_2 = generator(
                waveform,
                labels,
                noise_2
            )

            generated_1 = (
                waveform +
                RESIDUAL_SCALE * residual_1
            )

            generated_1 = torch.clamp(
                generated_1,
                -1.0,
                1.0
            )

            generated_2 = (
                waveform +
                RESIDUAL_SCALE * residual_2
            )

            generated_2 = torch.clamp(
                generated_2,
                -1.0,
                1.0
            )

            fake_score_1 = discriminator(
                generated_1,
                labels
            )

            # -------------------------------------------------
            # Adversarial loss
            # -------------------------------------------------

            adv_loss = generator_loss(
                fake_score_1
            )

            # -------------------------------------------------
            # Content preservation
            # -------------------------------------------------

            content_loss = torch.mean(
                torch.abs(
                    generated_1 - waveform
                )
            )

            # -------------------------------------------------
            # Residual regularization
            # -------------------------------------------------

            residual_loss = torch.mean(
                residual_1 ** 2
            )

            # -------------------------------------------------
            # Diversity loss
            #
            # Two different noises should not produce
            # exactly identical residuals.
            # -------------------------------------------------

            residual_difference = torch.mean(
                torch.abs(
                    residual_1 - residual_2
                )
            )

            diversity_loss = -residual_difference

            # -------------------------------------------------
            # Total generator loss
            # -------------------------------------------------

            g_loss = (
                adv_loss
                + CONTENT_WEIGHT * content_loss
                + RESIDUAL_WEIGHT * residual_loss
                + DIVERSITY_WEIGHT * diversity_loss
            )

            optimizer_g.zero_grad(
                set_to_none=True
            )

            g_loss.backward()

            optimizer_g.step()

            # -------------------------------------------------
            # Statistics
            # -------------------------------------------------

            total_g_loss += g_loss.item()
            total_d_loss += d_loss.item()
            total_content_loss += content_loss.item()
            total_residual_loss += residual_loss.item()
            total_diversity_loss += (
                diversity_loss.item()
            )

            batches += 1

        # =====================================================
        # Epoch statistics
        # =====================================================

        avg_g = total_g_loss / batches
        avg_d = total_d_loss / batches
        avg_content = (
            total_content_loss / batches
        )
        avg_residual = (
            total_residual_loss / batches
        )
        avg_diversity = (
            total_diversity_loss / batches
        )

        print(
            f"\nEpoch {epoch:02d}/{EPOCHS} | "
            f"G {avg_g:.4f} | "
            f"D {avg_d:.4f} | "
            f"Content {avg_content:.6f} | "
            f"Residual {avg_residual:.6f} | "
            f"Diversity {avg_diversity:.6f}"
        )

        # =====================================================
        # Save GAN-2 checkpoint
        # =====================================================

        torch.save(
            generator.state_dict(),
            os.path.join(
                CHECKPOINT_DIR,
                "generator_v2.pt"
            )
        )

        torch.save(
            discriminator.state_dict(),
            os.path.join(
                CHECKPOINT_DIR,
                "discriminator_v2.pt"
            )
        )

        torch.save(
            {
                "epoch": epoch,
                "generator": generator.state_dict(),
                "discriminator": discriminator.state_dict(),
                "optimizer_g": optimizer_g.state_dict(),
                "optimizer_d": optimizer_d.state_dict(),
                "config": {
                    "noise_dim": NOISE_DIM,
                    "residual_scale": RESIDUAL_SCALE,
                    "content_weight": CONTENT_WEIGHT,
                    "residual_weight": RESIDUAL_WEIGHT,
                    "diversity_weight": DIVERSITY_WEIGHT
                }
            },
            os.path.join(
                CHECKPOINT_DIR,
                "gan_training_state_v2.pt"
            )
        )

    print("\n" + "=" * 70)
    print("GAN-2 TRAINING COMPLETE")
    print("=" * 70)

    print("\nSaved:")
    print("  generator_v2.pt")
    print("  discriminator_v2.pt")
    print("  gan_training_state_v2.pt")

    print("\nGAN-1 checkpoints were NOT modified.")


if __name__ == "__main__":
    main()