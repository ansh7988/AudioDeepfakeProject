"""Verification re-run of the AASIST cross-dataset evaluation on the WaveFake test split.

Same model, checkpoint, preprocessing and P(FAKE) mapping as
src/benchmark_aasist_wavefake.py, but writes to a NEW folder (the original
results/aasist_wavefake_crossdataset/ is never touched) and additionally
reports EER, per-condition metrics, bootstrap 95% CIs and a comparison
against the earlier predictions.csv.

AASIST here is the official ASVspoof2019 LA checkpoint with NO training on our
data: this is a pretrained cross-dataset evaluation, not a supervised baseline.
"""
from pathlib import Path
import sys
import json
import hashlib
import platform
import numpy as np
import pandas as pd
import soundfile as sf
import torch

BASE = Path(r"E:\AudioDeepfakeProject")
REPO = BASE / "aasist_official"
CSV_PATH = BASE / "results" / "test.csv"
CHECKPOINT = BASE / "AASIST" / "AASIST.pth"
CONFIG = REPO / "config" / "AASIST.conf"
PREVIOUS = BASE / "results" / "aasist_wavefake_crossdataset" / "predictions.csv"
OUT = BASE / "results" / "aasist_wavefake_crossdataset_verify"
SAMPLE_RATE = 16000
NUM_SAMPLES = 64600
BATCH_SIZE = 8
THRESHOLD = 0.5  # fixed a priori; never tuned on test
SEED = 1234

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(BASE / "src"))
from models.AASIST import Model
from baseline_metrics import (point_metrics, bootstrap_ci, per_condition,
                              plot_confusion, plot_roc, write_json)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_audio(path):
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz, got {sr} Hz: {path}")
    if len(audio) == 0 or not np.isfinite(audio).all():
        raise ValueError(f"Empty or non-finite audio: {path}")
    # Official AASIST pad(): truncate long audio; tile short audio.
    if len(audio) >= NUM_SAMPLES:
        return audio[:NUM_SAMPLES]
    repeats = int(np.ceil(NUM_SAMPLES / len(audio)))
    return np.tile(audio, repeats)[:NUM_SAMPLES]


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"{OUT} is not empty; refusing to overwrite.")
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(CSV_PATH)
    assert set(df["label"].unique()) <= {0, 1}

    model = Model(config["model_config"]).to(device)
    state = torch.load(CHECKPOINT, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()

    p_real, p_fake = [], []
    with torch.inference_mode():
        for start in range(0, len(df), BATCH_SIZE):
            paths = df["filepath"].iloc[start:start + BATCH_SIZE]
            x = torch.from_numpy(np.stack([load_audio(p) for p in paths])).to(device)
            _, logits = model(x)
            probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
            # Official AASIST: class 1 = bona fide (REAL), class 0 = spoof (FAKE).
            p_real.extend(probs[:, 1].tolist())
            p_fake.extend(probs[:, 0].tolist())

    df["p_real"] = p_real
    df["p_fake"] = p_fake
    df["predicted_label"] = (df["p_fake"] >= THRESHOLD).astype(int)
    df["predicted_class"] = np.where(df["predicted_label"] == 1, "FAKE", "REAL")
    df["correct"] = df["predicted_label"] == df["label"]
    df.to_csv(OUT / "predictions.csv", index=False)

    y, s = df["label"].to_numpy(), df["p_fake"].to_numpy()
    overall = point_metrics(y, s, THRESHOLD)

    comparison = {"previous_predictions": str(PREVIOUS), "available": PREVIOUS.is_file()}
    if PREVIOUS.is_file():
        prev = pd.read_csv(PREVIOUS)
        same_order = bool((prev["filepath"] == df["filepath"]).all())
        diff = np.abs(prev["p_fake_aasist"].to_numpy() - df["p_fake"].to_numpy())
        comparison |= {
            "same_record_order": same_order,
            "max_abs_diff_p_fake": float(diff.max()),
            "mean_abs_diff_p_fake": float(diff.mean()),
            "n_prediction_disagreements": int(
                (prev["predicted_label"].to_numpy() != df["predicted_label"].to_numpy()).sum()),
        }

    metrics = {
        "model": "AASIST (official clovaai checkpoint, trained on ASVspoof2019 LA)",
        "evaluation_type": "pretrained cross-dataset evaluation; no training, tuning "
                           "or threshold selection on WaveFake data",
        "positive_class": "FAKE (label 1); score = P(FAKE) = softmax(logits)[:, 0]",
        "decision_threshold": THRESHOLD,
        "test_csv": str(CSV_PATH), "test_csv_md5": md5(CSV_PATH),
        "checkpoint": str(CHECKPOINT), "checkpoint_md5": md5(CHECKPOINT),
        "config": str(CONFIG),
        "preprocessing": f"mono, {SAMPLE_RATE} Hz, 2 s clips tiled to {NUM_SAMPLES} "
                         "samples (official AASIST pad), no resampling",
        "seed": SEED,
        "overall": overall,
        "bootstrap_95ci": bootstrap_ci(y, s, THRESHOLD),
        "per_condition": per_condition(df, "p_fake", THRESHOLD),
        "comparison_with_previous_run": comparison,
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        },
    }
    write_json(metrics, OUT / "metrics.json")
    plot_confusion(overall["confusion_matrix_rows_true_cols_pred"],
                   "AASIST (ASVspoof2019 LA) on WaveFake test", OUT / "confusion_matrix")
    plot_roc([("AASIST", y, s)], "AASIST (ASVspoof2019 LA) on WaveFake test",
             OUT / "roc_curve")

    print(json.dumps({k: overall[k] for k in overall if k != "eer_threshold_on_this_set_informational_only"}, indent=2))
    print("comparison:", json.dumps(comparison, indent=2))
    print("Saved to", OUT)


if __name__ == "__main__":
    main()
