from pathlib import Path
import sys
import json
import hashlib
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve
)

BASE = Path(r"E:\AudioDeepfakeProject")
REPO = BASE / "aasist_official"
CSV_PATH = BASE / "results" / "test.csv"
CHECKPOINT = BASE / "AASIST" / "AASIST.pth"
OUT = BASE / "results" / "aasist_wavefake_crossdataset"
SAMPLE_RATE = 16000
NUM_SAMPLES = 64600
BATCH_SIZE = 8

sys.path.insert(0, str(REPO))
from models.AASIST import Model

def require_file(path):
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")

for path in (CSV_PATH, CHECKPOINT, REPO / "config" / "AASIST.conf"):
    require_file(path)

OUT.mkdir(parents=True, exist_ok=True)

with open(REPO / "config" / "AASIST.conf", "r", encoding="utf-8") as f:
    config = json.load(f)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
print("Test CSV:", CSV_PATH)
print("Checkpoint:", CHECKPOINT)
print("Output directory:", OUT)

df = pd.read_csv(CSV_PATH)
if not {"filepath", "label"}.issubset(df.columns):
    raise ValueError("test.csv must contain filepath and label columns.")
if df.empty:
    raise ValueError("test.csv is empty.")
if not set(df["label"].unique()).issubset({0, 1}):
    raise ValueError("Expected WaveFake labels 0=REAL and 1=FAKE.")

missing = [p for p in df["filepath"].astype(str) if not Path(p).is_file()]
if missing:
    raise FileNotFoundError(
        f"{len(missing)} audio files are missing. First missing path: {missing[0]}"
    )

model = Model(config["model_config"]).to(device)
checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=True)
if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
    checkpoint = checkpoint["state_dict"]
model.load_state_dict(checkpoint, strict=True)
model.eval()

def load_audio(path):
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        raise ValueError(
            f"Expected {SAMPLE_RATE} Hz audio but found {sr} Hz: {path}. "
            "No implicit resampling is applied."
        )
    if not np.isfinite(audio).all():
        raise ValueError(f"Non-finite audio values found: {path}")
    if len(audio) == 0:
        raise ValueError(f"Empty audio file: {path}")
    # Match the official AASIST pad(): truncate long audio; tile short audio.
    if len(audio) > NUM_SAMPLES:
        audio = audio[:NUM_SAMPLES]
    elif len(audio) < NUM_SAMPLES:
        repeats = int(np.ceil(NUM_SAMPLES / len(audio)))
        audio = np.tile(audio, repeats)[:NUM_SAMPLES]
    return audio

y_true = df["label"].astype(int).to_numpy()
scores_real = []
scores_fake = []

with torch.inference_mode():
    for start in range(0, len(df), BATCH_SIZE):
        batch_df = df.iloc[start:start + BATCH_SIZE]
        waves = [load_audio(p) for p in batch_df["filepath"].astype(str)]
        x = torch.from_numpy(np.stack(waves)).to(device)
        _, logits = model(x)
        if logits.ndim != 2 or logits.shape[1] != 2:
            raise RuntimeError(f"Unexpected AASIST output shape: {tuple(logits.shape)}")
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        # Official AASIST training uses class 1=bonafide/REAL, class 0=spoof/FAKE.
        scores_real.extend(probs[:, 1].tolist())
        scores_fake.extend(probs[:, 0].tolist())
        print(f"Processed {min(start + len(batch_df), len(df))}/{len(df)}")

scores_real = np.asarray(scores_real, dtype=float)
scores_fake = np.asarray(scores_fake, dtype=float)

# Convert AASIST's class semantics into the WaveFake convention: 1=FAKE.
y_score_fake = scores_fake
y_pred = (y_score_fake >= 0.5).astype(int)

metrics = {
    "model": "AASIST official checkpoint (ASVspoof2019 LA)",
    "evaluation_type": "pretrained cross-dataset evaluation on WaveFake",
    "test_csv": str(CSV_PATH),
    "checkpoint": str(CHECKPOINT),
    "sample_rate_hz": SAMPLE_RATE,
    "input_samples": NUM_SAMPLES,
    "audio_preprocessing": "mono; official AASIST repeat-short / truncate-long preprocessing",
    "label_convention": {"0": "REAL", "1": "FAKE"},
    "score_convention": "P(FAKE) = softmax(logits)[class 0]",
    "decision_threshold": 0.5,
    "n_samples": int(len(y_true)),
    "n_real": int(np.sum(y_true == 0)),
    "n_fake": int(np.sum(y_true == 1)),
    "accuracy": float(accuracy_score(y_true, y_pred)),
    "precision_fake": float(precision_score(y_true, y_pred, zero_division=0)),
    "recall_fake": float(recall_score(y_true, y_pred, zero_division=0)),
    "f1_fake": float(f1_score(y_true, y_pred, zero_division=0)),
    "roc_auc_fake": float(roc_auc_score(y_true, y_score_fake)),
}

cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
metrics["confusion_matrix_labels"] = ["REAL", "FAKE"]
metrics["confusion_matrix_rows_true_cols_pred"] = cm.tolist()

predictions = df.copy()
predictions["p_real_aasist"] = scores_real
predictions["p_fake_aasist"] = scores_fake
predictions["predicted_label"] = y_pred
predictions["predicted_class"] = np.where(y_pred == 1, "FAKE", "REAL")
predictions["correct"] = (y_pred == y_true)
predictions.to_csv(OUT / "predictions.csv", index=False)

with open(OUT / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

with open(OUT / "classification_report.txt", "w", encoding="utf-8") as f:
    f.write(classification_report(
        y_true, y_pred, labels=[0, 1], target_names=["REAL", "FAKE"],
        digits=4, zero_division=0
    ))

plt.figure(figsize=(6.5, 5.5))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues", cbar=False,
    xticklabels=["REAL", "FAKE"], yticklabels=["REAL", "FAKE"],
    annot_kws={"size": 14}
)
plt.xlabel("Predicted label")
plt.ylabel("True label")
plt.title("AASIST — WaveFake Cross-Dataset Confusion Matrix")
plt.tight_layout()
plt.savefig(OUT / "confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.close()

fpr, tpr, _ = roc_curve(y_true, y_score_fake, pos_label=1)
plt.figure(figsize=(6.5, 5.5))
plt.plot(fpr, tpr, label=f"AASIST (AUC = {metrics['roc_auc_fake']:.4f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Chance")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("AASIST — WaveFake Cross-Dataset ROC Curve")
plt.legend(loc="lower right")
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(OUT / "roc_curve.png", dpi=300, bbox_inches="tight")
plt.close()

print("\n===== AASIST CROSS-DATASET RESULTS =====")
for key in ("n_samples", "n_real", "n_fake", "accuracy",
            "precision_fake", "recall_fake", "f1_fake", "roc_auc_fake"):
    print(f"{key}: {metrics[key]}")
print("Confusion matrix (rows=true REAL,FAKE; columns=predicted REAL,FAKE):")
print(cm)
print("\nSaved artifacts:")
for name in ("metrics.json", "classification_report.txt", "predictions.csv",
             "confusion_matrix.png", "roc_curve.png"):
    print(OUT / name)
print("\nNote: This is an ASVspoof2019-pretrained checkpoint evaluated cross-dataset on WaveFake.")
