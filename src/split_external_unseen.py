import os
import random
import shutil

BASE_DIR = r"E:\AudioDeepfakeProject"
SOURCE_DIR = os.path.join(BASE_DIR, "external_unseen")
OUTPUT_DIR = os.path.join(BASE_DIR, "external_unseen_split")

SEED = 42
random.seed(SEED)

# 21 train + 5 validation + 5 test per class
SPLIT_COUNTS = {
    "train": 21,
    "val": 5,
    "test": 5
}

EXTENSIONS = (".wav", ".ogg", ".mp3", ".flac")


def get_files(folder):

    return sorted([
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith(EXTENSIONS)
    ])


def split_class(files):

    files = files.copy()
    random.shuffle(files)

    train_end = SPLIT_COUNTS["train"]
    val_end = train_end + SPLIT_COUNTS["val"]

    return {
        "train": files[:train_end],
        "val": files[train_end:val_end],
        "test": files[val_end:]
    }


def copy_files(split_data, label):

    for split_name, files in split_data.items():

        output_folder = os.path.join(
            OUTPUT_DIR,
            split_name,
            label
        )

        os.makedirs(output_folder, exist_ok=True)

        for src in files:

            dst = os.path.join(
                output_folder,
                os.path.basename(src)
            )

            shutil.copy2(src, dst)


def main():

    print("=" * 60)
    print("EXTERNAL UNSEEN RECORDING-LEVEL SPLIT")
    print("=" * 60)

    real_files = get_files(
        os.path.join(SOURCE_DIR, "real")
    )

    fake_files = get_files(
        os.path.join(SOURCE_DIR, "fake")
    )

    print(f"\nREAL recordings : {len(real_files)}")
    print(f"FAKE recordings : {len(fake_files)}")

    if len(real_files) != 31 or len(fake_files) != 31:
        raise RuntimeError(
            "Expected exactly 31 REAL and 31 FAKE recordings."
        )

    real_split = split_class(real_files)
    fake_split = split_class(fake_files)

    copy_files(real_split, "real")
    copy_files(fake_split, "fake")

    print("\n" + "=" * 60)
    print("SPLIT COMPLETE")
    print("=" * 60)

    for split_name in ["train", "val", "test"]:

        print(
            f"{split_name.upper():8s} : "
            f"REAL={len(real_split[split_name])} "
            f"FAKE={len(fake_split[split_name])}"
        )

    print("\nOutput:")
    print(OUTPUT_DIR)

    print("\nSeed:", SEED)


if __name__ == "__main__":
    main()