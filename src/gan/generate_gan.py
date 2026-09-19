import os
import random

import torch
import torchaudio
import pandas as pd

from gan_dataset import GANDataset
from gan_model import ResidualGenerator


# ============================================================
# CONFIG
# ============================================================

TRAIN_CSV = "../../results/train.csv"

GENERATOR_CHECKPOINT = (
    "../../checkpoints/gan/generator_v1.pt"
)

OUTPUT_REAL_DIR = "../../gan_data/real"
OUTPUT_FAKE_DIR = "../../gan_data/fake"

METADATA_PATH = "../../results/gan_generated.csv"

NOISE_DIM = 64
NUM_CLASSES = 2

RESIDUAL_SCALE = 0.15

# First GAN experiment:
# 1200 generated samples = 25% of 4800 training samples
NUM_GENERATED = 1200

TARGET_SR = 16000


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("GAN SAMPLE GENERATION")
    print("=" * 60)

    print("Device:", DEVICE)
    print("Generator:", GENERATOR_CHECKPOINT)

    # --------------------------------------------------------
    # Create output directories
    # --------------------------------------------------------

    os.makedirs(
        OUTPUT_REAL_DIR,
        exist_ok=True
    )

    os.makedirs(
        OUTPUT_FAKE_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Load training dataset
    # --------------------------------------------------------

    dataset = GANDataset(
        TRAIN_CSV
    )

    print(
        "Source training samples:",
        len(dataset)
    )

    # --------------------------------------------------------
    # Load generator
    # --------------------------------------------------------

    generator = ResidualGenerator(
        noise_dim=NOISE_DIM,
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    checkpoint = torch.load(
        GENERATOR_CHECKPOINT,
        map_location=DEVICE
    )

    # Handle either state_dict or full checkpoint
    if "generator_state_dict" in checkpoint:
        generator.load_state_dict(
            checkpoint["generator_state_dict"]
        )
    else:
        generator.load_state_dict(
            checkpoint
        )

    generator.eval()

    print("Generator checkpoint loaded.")

    # --------------------------------------------------------
    # Generate balanced REAL / FAKE samples
    # --------------------------------------------------------

    num_real = NUM_GENERATED // 2
    num_fake = NUM_GENERATED - num_real

    selected_indices = list(
        range(len(dataset))
    )

    random.shuffle(
        selected_indices
    )

    metadata = []

    generated_count = 0

    # --------------------------------------------------------
    # Generation
    # --------------------------------------------------------

    with torch.no_grad():

        while generated_count < NUM_GENERATED:

            source_index = selected_indices[
                generated_count % len(selected_indices)
            ]

            waveform, original_label = dataset[
                source_index
            ]

            waveform = waveform.unsqueeze(0).to(
                DEVICE
            )

            # ------------------------------------------------
            # Preserve original class
            # ------------------------------------------------

            label = original_label.item()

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

            # ------------------------------------------------
            # Generate residual
            # ------------------------------------------------

            residual = generator(
                waveform,
                labels,
                noise
            )

            generated_waveform = torch.clamp(
                waveform +
                RESIDUAL_SCALE * residual,
                -1.0,
                1.0
            )

            generated_waveform = (
                generated_waveform
                .cpu()
                .squeeze(0)
            )

            # ------------------------------------------------
            # Save according to class
            # ------------------------------------------------

            if label == 0:

                output_dir = OUTPUT_REAL_DIR

                filename = (
                    f"gan_real_"
                    f"{generated_count:05d}.wav"
                )

            else:

                output_dir = OUTPUT_FAKE_DIR

                filename = (
                    f"gan_fake_"
                    f"{generated_count:05d}.wav"
                )

            output_path = os.path.join(
                output_dir,
                filename
            )

            torchaudio.save(
                output_path,
                generated_waveform,
                TARGET_SR
            )

            # ------------------------------------------------
            # Metadata
            # ------------------------------------------------

            metadata.append(
                {
                    "filepath": os.path.abspath(
                        output_path
                    ),
                    "label": label,
                    "source_index": source_index,
                    "source_type": "train",
                    "generator": "conditional_residual_gan_v1",
                }
            )

            generated_count += 1

            # ------------------------------------------------
            # Progress
            # ------------------------------------------------

            if generated_count % 100 == 0:

                print(
                    f"Generated "
                    f"{generated_count}/"
                    f"{NUM_GENERATED}"
                )

    # --------------------------------------------------------
    # Save metadata
    # --------------------------------------------------------

    metadata_df = pd.DataFrame(
        metadata
    )

    metadata_df.to_csv(
        METADATA_PATH,
        index=False
    )

    # --------------------------------------------------------
    # Final statistics
    # --------------------------------------------------------

    real_count = sum(
        1
        for item in metadata
        if item["label"] == 0
    )

    fake_count = sum(
        1
        for item in metadata
        if item["label"] == 1
    )

    print()
    print("=" * 60)
    print("GAN GENERATION COMPLETED")
    print("=" * 60)

    print(
        "Total generated:",
        generated_count
    )

    print(
        "REAL generated:",
        real_count
    )

    print(
        "FAKE generated:",
        fake_count
    )

    print()
    print("REAL directory:")
    print(OUTPUT_REAL_DIR)

    print()
    print("FAKE directory:")
    print(OUTPUT_FAKE_DIR)

    print()
    print("Metadata:")
    print(METADATA_PATH)


if __name__ == "__main__":
    main()