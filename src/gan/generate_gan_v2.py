import os
import random
import pandas as pd
import torch
import torchaudio

from gan_dataset import GANDataset
from gan_model import ResidualGenerator


# ============================================================
# CONFIG
# ============================================================

TRAIN_CSV = "../../results/train.csv"
CHECKPOINT = "../../checkpoints/gan/generator_v2.pt"

OUTPUT_ROOT = "../../gan_data_v2"
REAL_DIR = os.path.join(OUTPUT_ROOT, "real")
FAKE_DIR = os.path.join(OUTPUT_ROOT, "fake")

OUTPUT_CSV = "../../results/gan_generated_v2.csv"

NUM_SAMPLES = 1200
NOISE_DIM = 64
RESIDUAL_SCALE = 0.30

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SEED = 42


# ============================================================
# SETUP
# ============================================================

random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("GAN-2 SAMPLE GENERATION")
    print("=" * 70)

    print(f"\nDevice: {DEVICE}")

    # --------------------------------------------------------
    # Directories
    # --------------------------------------------------------

    os.makedirs(REAL_DIR, exist_ok=True)
    os.makedirs(FAKE_DIR, exist_ok=True)

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    dataset = GANDataset(TRAIN_CSV)

    print(f"Source samples: {len(dataset)}")
    print(f"Samples to generate: {NUM_SAMPLES}")

    # --------------------------------------------------------
    # Generator
    # --------------------------------------------------------

    generator = ResidualGenerator(
        noise_dim=NOISE_DIM,
        num_classes=2
    ).to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )

    generator.load_state_dict(checkpoint)
    generator.eval()

    print("Loaded: generator_v2.pt")

    # --------------------------------------------------------
    # Select source samples
    # --------------------------------------------------------

    # Try to keep generated dataset balanced
    real_indices = []
    fake_indices = []

    for i in range(len(dataset)):

        _, label = dataset[i]

        label = int(label)

        if label == 0:
            real_indices.append(i)
        else:
            fake_indices.append(i)

    random.shuffle(real_indices)
    random.shuffle(fake_indices)

    num_real = NUM_SAMPLES // 2
    num_fake = NUM_SAMPLES - num_real

    selected_real = real_indices[:num_real]
    selected_fake = fake_indices[:num_fake]

    selected_indices = (
        [(i, 0) for i in selected_real] +
        [(i, 1) for i in selected_fake]
    )

    random.shuffle(selected_indices)

    # --------------------------------------------------------
    # Generation
    # --------------------------------------------------------

    metadata = []

    with torch.no_grad():

        for count, (source_index, label) in enumerate(
            selected_indices,
            start=1
        ):

            waveform, source_label = dataset[
                source_index
            ]

            waveform = waveform.unsqueeze(0).to(
                DEVICE
            )

            labels = torch.tensor(
                [label],
                dtype=torch.long,
                device=DEVICE
            )

            noise = torch.randn(
                1,
                NOISE_DIM,
                device=DEVICE
            )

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

            # ------------------------------------------------
            # Output path
            # ------------------------------------------------

            if label == 0:
                output_dir = REAL_DIR
                source_type = "real"
            else:
                output_dir = FAKE_DIR
                source_type = "fake"

            filename = (
                f"gan_v2_{count:04d}_"
                f"source_{source_index:04d}.wav"
            )

            output_path = os.path.join(
                output_dir,
                filename
            )

            # ------------------------------------------------
            # Save
            # ------------------------------------------------

            torchaudio.save(
                output_path,
                 generated.squeeze(0).cpu(),
    16000
            )

            metadata.append({
                "filepath": os.path.abspath(
                    output_path
                ),
                "label": label,
                "source_index": source_index,
                "source_type": source_type,
                "generator": "GAN-2"
            })

            if count % 100 == 0:
                print(
                    f"Generated {count}/{NUM_SAMPLES}"
                )

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    metadata_df = pd.DataFrame(metadata)

    metadata_df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    # --------------------------------------------------------
    # Final statistics
    # --------------------------------------------------------

    real_count = int(
        (metadata_df["label"] == 0).sum()
    )

    fake_count = int(
        (metadata_df["label"] == 1).sum()
    )

    print("\n" + "=" * 70)
    print("GENERATION COMPLETE")
    print("=" * 70)

    print(f"\nTotal generated: {len(metadata_df)}")
    print(f"REAL: {real_count}")
    print(f"FAKE: {fake_count}")

    print(f"\nOutput:")
    print(f"  {OUTPUT_ROOT}")

    print(f"\nMetadata:")
    print(f"  {OUTPUT_CSV}")

    print("\nGAN-1 files were NOT modified.")
    print("E4 checkpoint was NOT modified.")


if __name__ == "__main__":
    main()