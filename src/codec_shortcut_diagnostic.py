"""Codec / file-format shortcut diagnostic for the final E4 + GAN model.

In external_final every FAKE file is MP3 (24 kHz, mono, 48 kbps) and every
REAL file is Opus-in-OGG (48 kHz) or AAC-in-M4A (44.1 kHz). A detector could
therefore separate the classes by codec artifacts instead of synthesis
artifacts. This script re-encodes the untouched 30-recording external test set
into each class's codec profile and re-scores every version with the same
checkpoint, loader, chunking, aggregation and FIXED thresholds as
src/evaluate_topk_final.py. Inference only: no training, no threshold choice.

Reading the result:
  * REAL -> fake MP3 profile vs REAL -> its own profile (re-encode control):
    a large rise in P(fake) only for the MP3 profile means the codec drives
    the decision.
  * FAKE -> Opus / AAC profile vs FAKE -> MP3 (re-encode control): a large
    drop in P(fake) means the same thing in the other direction.
"""
import io
import os
import sys
import json
import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchaudio

BASE = Path(r"E:\AudioDeepfakeProject")
sys.path.insert(0, str(BASE / "src"))
from e4_model import E4MultiScaleCNN
from baseline_metrics import write_json
from sklearn.metrics import roc_auc_score, confusion_matrix

TEST_DIR = BASE / "external_final_split" / "test"
CHECKPOINT = BASE / "checkpoints" / "best_e4_gan_final_v2.pt"
OUT = BASE / "results" / "codec_shortcut_diagnostic"
SAMPLE_RATE = 16000
NUM_SAMPLES = SAMPLE_RATE * 2
THRESHOLDS = {"mean": 0.26, "top3": 0.41, "top5": 0.41}  # as in evaluate_topk_final.py
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Encoder settings reproduce the profiles measured with ffprobe on the data.
PROFILES = {
    "mp3_24k_48kbps": ("mp3", ["-c:a", "libmp3lame", "-ar", "24000", "-ac", "1", "-b:a", "48k"]),
    "opus_48k_18kbps": ("ogg", ["-c:a", "libopus", "-ar", "48000", "-ac", "1", "-b:a", "18k"]),
    "aac_44k_128kbps": ("m4a", ["-c:a", "aac", "-ar", "44100", "-ac", "1", "-b:a", "128k"]),
}


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


# ---- identical to src/evaluate_topk_final.py ----
def load_audio(path):
    loader = "torchaudio"
    try:
        waveform, sr = torchaudio.load(path)
    except Exception:
        loader = "ffmpeg_fallback"
        result = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-f", "wav", "-ac", "1",
             "-ar", str(SAMPLE_RATE), "pipe:1"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        waveform, sr = torchaudio.load(io.BytesIO(result.stdout), format="wav")
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
    waveform = waveform.squeeze(0)
    peak = waveform.abs().max()
    if peak > 0:
        waveform = waveform / peak
    return waveform, loader


def make_chunks(waveform):
    chunks = []
    for start in range(0, max(len(waveform), 1), NUM_SAMPLES):
        chunk = waveform[start:start + NUM_SAMPLES]
        if chunk.shape[0] < NUM_SAMPLES:
            padded = torch.zeros(NUM_SAMPLES)
            padded[:chunk.shape[0]] = chunk
            chunk = padded
        chunks.append(chunk)
    return chunks


@torch.no_grad()
def score_recording(model, path):
    waveform, loader = load_audio(path)
    probs = [torch.sigmoid(model(c.reshape(1, 1, NUM_SAMPLES).to(DEVICE))).item()
             for c in make_chunks(waveform)]
    s = np.sort(probs)
    return {"mean": float(np.mean(probs)), "top3": float(np.mean(s[-3:])),
            "top5": float(np.mean(s[-5:])), "n_chunks": len(probs), "loader": loader}
# -------------------------------------------------


def transcode(src, profile, dst_dir):
    ext, args = PROFILES[profile]
    dst = dst_dir / f"{src.stem}.{ext}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-n", "-i", str(src), "-vn", *args, str(dst)],
                   check=True)
    return dst


def summarize(df):
    rows = []
    for cond, g in df.groupby("condition", sort=False):
        row = {"condition": cond, "n": len(g)}
        for agg, thr in THRESHOLDS.items():
            y, s = g["label"].to_numpy(), g[f"p_{agg}"].to_numpy()
            pred = (s >= thr).astype(int)
            tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
            row |= {f"{agg}_acc": (tp + tn) / len(g),
                    f"{agg}_auc": roc_auc_score(y, s) if len(set(y)) == 2 else np.nan,
                    f"{agg}_real_called_fake": int(fp), f"{agg}_fake_called_real": int(fn)}
        row["mean_p_fake_REAL"] = g.loc[g.label == 0, "p_mean"].mean()
        row["mean_p_fake_FAKE"] = g.loc[g.label == 1, "p_mean"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"{OUT} is not empty; refusing to overwrite.")
    OUT.mkdir(parents=True)
    torch.manual_seed(0)

    model = E4MultiScaleCNN().to(DEVICE)
    ckpt = torch.load(CHECKPOINT, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"] if isinstance(ckpt, dict)
                          and "model_state_dict" in ckpt else ckpt)
    model.eval()

    files = [(p, 0 if label == "real" else 1)
             for label in ("real", "fake")
             for p in sorted((TEST_DIR / label).iterdir()) if p.is_file()]

    records = []
    for src, label in files:
        versions = {"original": src}
        for profile in PROFILES:
            versions[profile] = transcode(src, profile, OUT / "transcoded" / profile /
                                          ("real" if label == 0 else "fake"))
        for cond, path in versions.items():
            r = score_recording(model, path)
            records.append({"file": src.name, "label": label,
                            "source_format": src.suffix.lower(), "condition": cond,
                            "p_mean": r["mean"], "p_top3": r["top3"], "p_top5": r["top5"],
                            "n_chunks": r["n_chunks"], "loader": r["loader"]})
        print(f"{'FAKE' if label else 'REAL'} {src.name:14s} " + " ".join(
            f"{rec['condition']}={rec['p_mean']:.3f}" for rec in records[-len(versions):]),
            flush=True)

    df = pd.DataFrame(records)
    df.to_csv(OUT / "per_recording_scores.csv", index=False)
    summary = summarize(df)
    summary.to_csv(OUT / "summary_by_condition.csv", index=False)

    # Change of mean P(fake) vs original, per recording
    wide = df.pivot(index=["file", "label", "source_format"], columns="condition",
                    values="p_mean").reset_index()
    for profile in PROFILES:
        wide[f"delta_{profile}"] = wide[profile] - wide["original"]
    wide.to_csv(OUT / "per_recording_delta_mean_p_fake.csv", index=False)

    write_json({
        "purpose": __doc__.strip(),
        "checkpoint": str(CHECKPOINT), "checkpoint_md5": md5(CHECKPOINT),
        "test_dir": str(TEST_DIR), "n_recordings": len(files),
        "thresholds_fixed": THRESHOLDS,
        "encoder_profiles": {k: " ".join(v[1]) for k, v in PROFILES.items()},
        "ffmpeg_version": subprocess.run(["ffmpeg", "-version"], capture_output=True,
                                         text=True).stdout.splitlines()[0],
        "torch": torch.__version__, "torchaudio": torchaudio.__version__,
    }, OUT / "run_info.json")

    pd.set_option("display.width", 200)
    print("\n", summary.round(4).to_string(index=False))
    print("\nMean change in P(fake) [mean aggregation] vs original:")
    print(wide.groupby("label")[[f"delta_{p}" for p in PROFILES]].mean().round(4)
          .rename(index={0: "REAL", 1: "FAKE"}).to_string())


if __name__ == "__main__":
    main()
