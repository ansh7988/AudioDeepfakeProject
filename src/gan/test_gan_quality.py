import os
import numpy as np
import pandas as pd
import torch
import torchaudio

from gan_dataset import GANDataset


# ============================================================
# CONFIG
# ============================================================

TRAIN_CSV = "../../results/train.csv"
GENERATED_CSV = "../../results/gan_generated.csv"

TARGET_LENGTH = 32000
EPS = 1e-8


# ============================================================
# HELPERS
# ============================================================

def load_generated_waveform(path):
    waveform, sr = torchaudio.load(path)

    # Mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample if required
    if sr != 16000:
        waveform = torchaudio.functional.resample(
            waveform, sr, 16000
        )

    # Crop / pad
    if waveform.shape[1] > TARGET_LENGTH:
        waveform = waveform[:, :TARGET_LENGTH]

    elif waveform.shape[1] < TARGET_LENGTH:
        waveform = torch.nn.functional.pad(
            waveform,
            (0, TARGET_LENGTH - waveform.shape[1])
        )

    return waveform


def correlation(x, y):
    x = x.flatten().numpy()
    y = y.flatten().numpy()

    x = x - x.mean()
    y = y - y.mean()

    denominator = np.sqrt(
        np.sum(x ** 2) * np.sum(y ** 2)
    ) + EPS

    return float(np.sum(x * y) / denominator)


def statistics(values):
    values = np.array(values)

    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("GAN QUALITY EVALUATION")
    print("=" * 70)

    if not os.path.exists(GENERATED_CSV):
        raise FileNotFoundError(
            f"Generated metadata not found: {GENERATED_CSV}"
        )

    # --------------------------------------------------------
    # Load metadata
    # --------------------------------------------------------

    generated_df = pd.read_csv(GENERATED_CSV)

    print(f"\nGenerated samples found: {len(generated_df)}")

    # --------------------------------------------------------
    # Load original training dataset
    # --------------------------------------------------------

    dataset = GANDataset(TRAIN_CSV)

    print(f"Original training samples: {len(dataset)}")

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    mad_values = []
    rms_diff_values = []
    perturbation_ratios = []
    correlations = []
    source_rms_values = []
    generated_rms_values = []
    peak_values = []

    valid_count = 0

    # --------------------------------------------------------
    # Compare every generated sample with its source
    # --------------------------------------------------------

    for idx, row in generated_df.iterrows():

        generated_path = row["filepath"]
        source_index = int(row["source_index"])

        if not os.path.exists(generated_path):
            continue

        try:
            source_waveform, source_label = dataset[source_index]
            generated_waveform = load_generated_waveform(
                generated_path
            )

            source_waveform = source_waveform.float()
            generated_waveform = generated_waveform.float()

            # Ensure same shape
            if source_waveform.shape != generated_waveform.shape:
                continue

            # Difference
            difference = generated_waveform - source_waveform

            mad = torch.mean(
                torch.abs(difference)
            ).item()

            rms_diff = torch.sqrt(
                torch.mean(difference ** 2)
            ).item()

            source_rms = torch.sqrt(
                torch.mean(source_waveform ** 2)
            ).item()

            generated_rms = torch.sqrt(
                torch.mean(generated_waveform ** 2)
            ).item()

            perturbation_ratio = (
                rms_diff / (source_rms + EPS)
            )

            corr = correlation(
                source_waveform,
                generated_waveform
            )

            peak = torch.max(
                torch.abs(generated_waveform)
            ).item()

            mad_values.append(mad)
            rms_diff_values.append(rms_diff)
            perturbation_ratios.append(
                perturbation_ratio
            )
            correlations.append(corr)
            source_rms_values.append(source_rms)
            generated_rms_values.append(generated_rms)
            peak_values.append(peak)

            valid_count += 1

        except Exception as e:
            print(
                f"Warning: failed sample {idx}: {e}"
            )

    # --------------------------------------------------------
    # Results
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("VALIDATION")
    print("=" * 70)

    print(f"Valid generated samples: {valid_count}")
    print(
        f"Invalid/missing samples: "
        f"{len(generated_df) - valid_count}"
    )

    print("\nLabel distribution:")
    print(generated_df["label"].value_counts().sort_index())

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    mad_stats = statistics(mad_values)
    rms_stats = statistics(rms_diff_values)
    perturb_stats = statistics(perturbation_ratios)
    corr_stats = statistics(correlations)

    print("\n" + "=" * 70)
    print("WAVEFORM DIFFERENCE")
    print("=" * 70)

    print("\nMean Absolute Difference (MAD)")
    for k, v in mad_stats.items():
        print(f"{k:>8}: {v:.8f}")

    print("\nRMS Difference")
    for k, v in rms_stats.items():
        print(f"{k:>8}: {v:.8f}")

    print("\nPerturbation Ratio")
    for k, v in perturb_stats.items():
        print(f"{k:>8}: {v:.8f}")

    print("\nWaveform Correlation")
    for k, v in corr_stats.items():
        print(f"{k:>8}: {v:.8f}")

    print("\nSource RMS:")
    print(
        f"Mean: {np.mean(source_rms_values):.8f}"
    )

    print("\nGenerated RMS:")
    print(
        f"Mean: {np.mean(generated_rms_values):.8f}"
    )

    print("\nGenerated Peak Amplitude:")
    print(
        f"Mean: {np.mean(peak_values):.8f}"
    )

    # --------------------------------------------------------
    # Identity-collapse diagnostic
    # --------------------------------------------------------

    mean_perturbation = perturb_stats["mean"]
    mean_correlation = corr_stats["mean"]

    print("\n" + "=" * 70)
    print("GAN DIAGNOSTIC")
    print("=" * 70)

    print(
        f"\nAverage perturbation ratio: "
        f"{mean_perturbation:.6f}"
    )

    print(
        f"Average waveform correlation: "
        f"{mean_correlation:.6f}"
    )

    if mean_perturbation < 0.01:
        print(
            "\n[WARNING] Generator modification is extremely small."
        )
        print(
            "This strongly suggests near-identity / "
            "residual collapse."
        )

    elif mean_perturbation < 0.05:
        print(
            "\n[INFO] Generator produces relatively small "
            "waveform modifications."
        )
        print(
            "Further analysis is required before using "
            "these samples for augmentation."
        )

    else:
        print(
            "\n[INFO] Generator produces meaningful "
            "waveform-level variation."
        )

    if mean_correlation > 0.99:
        print(
            "[WARNING] Very high source/generated correlation."
        )

    print("\n" + "=" * 70)
    print("FINAL STATUS")
    print("=" * 70)

    if mean_perturbation < 0.01:
        print(
            "\nGAN-1 RESULT: NOT READY FOR E4 AUGMENTATION"
        )
        print(
            "Reason: generator appears to behave "
            "close to an identity mapping."
        )
        print(
            "\nNext step: improve GAN training "
            "instead of training E4+GAN."
        )

    else:
        print(
            "\nGAN-1 RESULT: REQUIRES FURTHER VALIDATION"
        )
        print(
            "The generator is producing measurable "
            "variation."
        )
        print(
            "Next step: inspect generated audio and "
            "test whether it improves E4."
        )

    print("\nDone.")


if __name__ == "__main__":
    main()