from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

DATASET = Path("dataset/wavefake_2s")
OUTPUT = Path("results")
OUTPUT.mkdir(exist_ok=True)

REAL_DIR = DATASET / "real_voice_real_bg_wf_2s"
FAKE_DIR = DATASET / "fake_voice_real_bg_wf_2s"


def collect_files(folder, label):
    rows = []

    for condition_dir in folder.iterdir():
        if not condition_dir.is_dir():
            continue

        condition = condition_dir.name

        for wav in condition_dir.rglob("*.wav"):
            rows.append({
                "filepath": str(wav.resolve()),
                "label": label,
                "condition": condition
            })

    return rows


def main():
    real = collect_files(REAL_DIR, 0)
    fake = collect_files(FAKE_DIR, 1)

    df = pd.DataFrame(real + fake)

    print("Total:", len(df))
    print("\nLabels:")
    print(df["label"].value_counts())
    print("\nConditions:")
    print(df["condition"].value_counts())

    # Stratify using label + condition
    df["stratify_key"] = (
        df["label"].astype(str) + "_" + df["condition"]
    )

    train_df, temp_df = train_test_split(
        df,
        test_size=0.20,
        random_state=42,
        stratify=df["stratify_key"]
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=42,
        stratify=temp_df["stratify_key"]
    )

    for split_df in [train_df, val_df, test_df]:
        split_df.drop(columns=["stratify_key"], inplace=True)

    train_df.to_csv(OUTPUT / "train.csv", index=False)
    val_df.to_csv(OUTPUT / "val.csv", index=False)
    test_df.to_csv(OUTPUT / "test.csv", index=False)

    print("\nSPLIT RESULTS")
    print("Train:", len(train_df))
    print("Val:  ", len(val_df))
    print("Test: ", len(test_df))

    print("\nTrain distribution:")
    print(pd.crosstab(train_df["condition"], train_df["label"]))

    print("\nValidation distribution:")
    print(pd.crosstab(val_df["condition"], val_df["label"]))

    print("\nTest distribution:")
    print(pd.crosstab(test_df["condition"], test_df["label"]))


if __name__ == "__main__":
    main()