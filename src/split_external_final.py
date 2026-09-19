import random
import shutil
from pathlib import Path

# =========================
# CONFIG
# =========================
SOURCE = Path(r"E:\AudioDeepfakeProject\external_final")
OUTPUT = Path(r"E:\AudioDeepfakeProject\external_final_split")

SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac", ".m4a"}


# =========================
# FUNCTIONS
# =========================
def get_files(folder):
    return sorted(
        [
            f for f in folder.iterdir()
            if f.is_file() and f.suffix.lower() in EXTENSIONS
        ]
    )


def split_files(files):
    random.shuffle(files)

    n = len(files)

    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    train = files[:n_train]
    val = files[n_train:n_train + n_val]
    test = files[n_train + n_val:]

    return train, val, test


def copy_files(files, destination):
    destination.mkdir(parents=True, exist_ok=True)

    for file in files:
        shutil.copy2(file, destination / file.name)


# =========================
# MAIN
# =========================
def main():

    random.seed(SEED)

    if not SOURCE.exists():
        raise FileNotFoundError(f"Dataset not found: {SOURCE}")

    # Remove old split
    if OUTPUT.exists():
        print("Removing old split...")
        shutil.rmtree(OUTPUT)

    # Create folders
    for split in ["train", "val", "test"]:
        for label in ["real", "fake"]:
            (OUTPUT / split / label).mkdir(
                parents=True,
                exist_ok=True
            )

    total_counts = {}

    for label in ["real", "fake"]:

        source_folder = SOURCE / label

        if not source_folder.exists():
            raise FileNotFoundError(
                f"Missing folder: {source_folder}"
            )

        files = get_files(source_folder)

        print(f"\n{label.upper()} recordings found: {len(files)}")

        train, val, test = split_files(files)

        copy_files(
            train,
            OUTPUT / "train" / label
        )

        copy_files(
            val,
            OUTPUT / "val" / label
        )

        copy_files(
            test,
            OUTPUT / "test" / label
        )

        total_counts[label] = {
            "total": len(files),
            "train": len(train),
            "val": len(val),
            "test": len(test)
        }

    # =========================
    # SUMMARY
    # =========================

    print("\n" + "=" * 50)
    print("FINAL DATASET SPLIT")
    print("=" * 50)

    for label in ["real", "fake"]:
        c = total_counts[label]

        print(
            f"{label.upper():5} | "
            f"Total: {c['total']:3} | "
            f"Train: {c['train']:3} | "
            f"Val: {c['val']:3} | "
            f"Test: {c['test']:3}"
        )

    print("-" * 50)

    train_total = (
        total_counts["real"]["train"]
        + total_counts["fake"]["train"]
    )

    val_total = (
        total_counts["real"]["val"]
        + total_counts["fake"]["val"]
    )

    test_total = (
        total_counts["real"]["test"]
        + total_counts["fake"]["test"]
    )

    print(f"TRAIN TOTAL: {train_total}")
    print(f"VAL TOTAL:   {val_total}")
    print(f"TEST TOTAL:  {test_total}")
    print(f"ALL TOTAL:   {train_total + val_total + test_total}")

    print("\nSplit created successfully:")
    print(OUTPUT)


if __name__ == "__main__":
    main()