import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from gan_dataset import GANDataset
from gan_model import ResidualGenerator, ConditionalDiscriminator


# ============================================================
# CONFIG
# ============================================================

TRAIN_CSV = "../../results/train.csv"

CHECKPOINT_DIR = "../../checkpoints/gan"

GENERATOR_CHECKPOINT = os.path.join(
    CHECKPOINT_DIR,
    "generator_v1.pt"
)

DISCRIMINATOR_CHECKPOINT = os.path.join(
    CHECKPOINT_DIR,
    "discriminator_v1.pt"
)

SAMPLE_CHECKPOINT = os.path.join(
    CHECKPOINT_DIR,
    "gan_training_state_v1.pt"
)


# Training parameters
BATCH_SIZE = 8
EPOCHS = 20

NOISE_DIM = 64
NUM_CLASSES = 2

LR = 2e-4

# Residual strength
RESIDUAL_SCALE = 0.15

# Loss weights
CONTENT_WEIGHT = 20.0
RESIDUAL_WEIGHT = 2.0

NUM_WORKERS = 0


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# HINGE GAN LOSSES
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

    print("=" * 60)
    print("CONDITIONAL RESIDUAL GAN TRAINING")
    print("=" * 60)

    print("Device:", DEVICE)
    print("Training CSV:", TRAIN_CSV)
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)

    os.makedirs(
        CHECKPOINT_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # DATASET
    # --------------------------------------------------------

    dataset = GANDataset(
        TRAIN_CSV
    )

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda")
    )

    print("Training samples:", len(dataset))
    print("Batches per epoch:", len(dataloader))

    # --------------------------------------------------------
    # MODELS
    # --------------------------------------------------------

    generator = ResidualGenerator(
        noise_dim=NOISE_DIM,
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    discriminator = ConditionalDiscriminator(
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    # --------------------------------------------------------
    # OPTIMIZERS
    # --------------------------------------------------------

    optimizer_g = torch.optim.Adam(
        generator.parameters(),
        lr=LR,
        betas=(0.5, 0.999)
    )

    optimizer_d = torch.optim.Adam(
        discriminator.parameters(),
        lr=LR,
        betas=(0.5, 0.999)
    )

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    for epoch in range(1, EPOCHS + 1):

        generator.train()
        discriminator.train()

        total_g_loss = 0.0
        total_d_loss = 0.0
        total_content_loss = 0.0
        total_residual_loss = 0.0

        for batch_idx, (waveform, labels) in enumerate(
            dataloader,
            start=1
        ):

            waveform = waveform.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            batch_size = waveform.size(0)

            # =================================================
            # 1. TRAIN DISCRIMINATOR
            # =================================================

            noise = torch.randn(
                batch_size,
                NOISE_DIM,
                device=DEVICE
            )

            residual = generator(
                waveform,
                labels,
                noise
            )

            fake_waveform = torch.clamp(
                waveform +
                RESIDUAL_SCALE * residual,
                -1.0,
                1.0
            )

            # Real score
            real_score = discriminator(
                waveform,
                labels
            )

            # Fake score
            fake_score = discriminator(
                fake_waveform.detach(),
                labels
            )

            loss_d = discriminator_loss(
                real_score,
                fake_score
            )

            optimizer_d.zero_grad(
                set_to_none=True
            )

            loss_d.backward()

            optimizer_d.step()

            # =================================================
            # 2. TRAIN GENERATOR
            # =================================================

            noise = torch.randn(
                batch_size,
                NOISE_DIM,
                device=DEVICE
            )

            residual = generator(
                waveform,
                labels,
                noise
            )

            fake_waveform = torch.clamp(
                waveform +
                RESIDUAL_SCALE * residual,
                -1.0,
                1.0
            )

            fake_score = discriminator(
                fake_waveform,
                labels
            )

            # Adversarial loss
            loss_adv = generator_loss(
                fake_score
            )

            # Keep generated audio acoustically close
            content_loss = F.l1_loss(
                fake_waveform,
                waveform
            )

            # Prevent excessively large residual
            residual_loss = torch.mean(
                torch.abs(residual)
            )

            loss_g = (
                loss_adv
                + CONTENT_WEIGHT * content_loss
                + RESIDUAL_WEIGHT * residual_loss
            )

            optimizer_g.zero_grad(
                set_to_none=True
            )

            loss_g.backward()

            optimizer_g.step()

            # =================================================
            # STATISTICS
            # =================================================

            total_g_loss += loss_g.item()
            total_d_loss += loss_d.item()
            total_content_loss += content_loss.item()
            total_residual_loss += residual_loss.item()

            if batch_idx % 50 == 0:

                print(
                    f"Epoch [{epoch:02d}/{EPOCHS}] "
                    f"Batch [{batch_idx:04d}/{len(dataloader)}] "
                    f"D: {loss_d.item():.4f} "
                    f"G: {loss_g.item():.4f} "
                    f"Content: {content_loss.item():.4f}"
                )

        # ----------------------------------------------------
        # EPOCH RESULTS
        # ----------------------------------------------------

        num_batches = len(dataloader)

        avg_g_loss = (
            total_g_loss / num_batches
        )

        avg_d_loss = (
            total_d_loss / num_batches
        )

        avg_content_loss = (
            total_content_loss / num_batches
        )

        avg_residual_loss = (
            total_residual_loss / num_batches
        )

        print()
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"G Loss: {avg_g_loss:.4f} | "
            f"D Loss: {avg_d_loss:.4f} | "
            f"Content: {avg_content_loss:.4f} | "
            f"Residual: {avg_residual_loss:.4f}"
        )

        # ----------------------------------------------------
        # SAVE CHECKPOINTS
        # ----------------------------------------------------

        torch.save(
            generator.state_dict(),
            GENERATOR_CHECKPOINT
        )

        torch.save(
            discriminator.state_dict(),
            DISCRIMINATOR_CHECKPOINT
        )

        torch.save(
            {
                "epoch": epoch,
                "generator_state_dict":
                    generator.state_dict(),
                "discriminator_state_dict":
                    discriminator.state_dict(),
                "optimizer_g_state_dict":
                    optimizer_g.state_dict(),
                "optimizer_d_state_dict":
                    optimizer_d.state_dict(),
                "noise_dim": NOISE_DIM,
                "num_classes": NUM_CLASSES,
                "residual_scale": RESIDUAL_SCALE,
            },
            SAMPLE_CHECKPOINT
        )

        print(
            "Checkpoint saved."
        )

        print("-" * 60)

    print()
    print("=" * 60)
    print("GAN TRAINING COMPLETED")
    print("=" * 60)

    print(
        "Generator:",
        GENERATOR_CHECKPOINT
    )

    print(
        "Discriminator:",
        DISCRIMINATOR_CHECKPOINT
    )


if __name__ == "__main__":
    main()