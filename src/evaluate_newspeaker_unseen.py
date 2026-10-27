"""Unseen-speaker evaluation of the final E4 + GAN model on the new speaker (S2).

external_newspeaker/ holds 40 REAL recordings of a speaker who does not occur
in external_final, and 40 FAKE recordings of that speaker's voice made with the
same generator as before. None of these files was used for training, model
selection or threshold selection. The model, loader, 2 s chunking, Mean /
Top-3 / Top-5 aggregation and the FIXED thresholds (0.26 / 0.41 / 0.41) are
exactly those of src/evaluate_topk_final.py. Inference only.

Original files are never renamed or modified; manifest.csv maps each file to a
stable ID (S2_REAL_001 ... S2_FAKE_040) taken from the number in its file name.
"""
import re
import sys
import json
import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

BASE = Path(r"E:\AudioDeepfakeProject")
sys.path.insert(0, str(BASE / "src"))
from e4_model import E4MultiScaleCNN
from baseline_metrics import point_metrics, bootstrap_ci, plot_roc, write_json
from codec_shortcut_diagnostic import load_audio, make_chunks, NUM_SAMPLES

DATA = BASE / "external_newspeaker"
CHECKPOINT = BASE / "checkpoints" / "best_e4_gan_final_v2.pt"
OUT = BASE / "results" / "newspeaker_unseen_eval"
THRESHOLDS = {"mean": 0.26, "top3": 0.41, "top5": 0.41}
AGG_NAMES = {"mean": "Mean", "top3": "Top-3", "top5": "Top-5"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "stream=codec_name,sample_rate,channels,bit_rate:format=duration",
                          "-of", "json", str(path)], capture_output=True, text=True, check=True)
    info = json.loads(out.stdout)
    s = info["streams"][0]
    return {"codec": s["codec_name"], "sample_rate": int(s["sample_rate"]),
            "channels": int(s["channels"]), "bit_rate": int(s.get("bit_rate", 0)),
            "duration_s": float(info["format"]["duration"])}


def build_manifest():
    rows = []
    for label_name, label in (("real", 0), ("fake", 1)):
        for path in sorted(p for p in (DATA / label_name).rglob("*") if p.is_file()):
            number = int(re.search(r"(\d+)", path.name).group(1))
            rows.append({"id": f"S2_{label_name.upper()}_{number:03d}", "label": label,
                         "speaker_id": "S2", "path": str(path), "md5": md5(path), **probe(path)})
    df = pd.DataFrame(rows).sort_values(["label", "id"]).reset_index(drop=True)
    if df["id"].duplicated().any() or df["md5"].duplicated().any():
        raise ValueError("Duplicate IDs or duplicate audio content in external_newspeaker.")
    return df


@torch.no_grad()
def chunk_probs(model, path):
    waveform, loader = load_audio(path)
    probs = [torch.sigmoid(model(c.reshape(1, 1, NUM_SAMPLES).to(DEVICE))).item()
             for c in make_chunks(waveform)]
    return probs, loader


def plot_confusions(metrics, path_stem):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, agg in zip(axes, THRESHOLDS):
        sns.heatmap(np.asarray(metrics[agg]["confusion_matrix_rows_true_cols_pred"]),
                    annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["REAL", "FAKE"], yticklabels=["REAL", "FAKE"],
                    annot_kws={"size": 14})
        ax.set_title(f"{AGG_NAMES[agg]} (threshold {THRESHOLDS[agg]:.2f})")
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
    fig.suptitle("E4 + GAN on unseen speaker S2 (40 REAL, 40 FAKE)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_scores(df, path_stem):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for label, color, name in ((0, "#2b6cb0", "REAL"), (1, "#c53030", "FAKE")):
        g = df[df.label == label].sort_values("p_mean")
        x = np.arange(len(g)) + (0 if label == 0 else len(df[df.label == 0]) + 2)
        ax.scatter(x, g["p_mean"], s=18, color=color, label=f"{name} (n={len(g)})")
    ax.axhline(THRESHOLDS["mean"], ls="--", color="grey", lw=1,
               label=f"Decision threshold ({THRESHOLDS['mean']:.2f})")
    ax.set_xticks([])
    ax.set_xlabel("Recordings (sorted within class)")
    ax.set_ylabel("Recording-level P(fake), mean aggregation")
    ax.set_ylim(0, 1)
    ax.set_title("Per-recording scores on unseen speaker S2")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"{OUT} is not empty; refusing to overwrite.")
    OUT.mkdir(parents=True)
    torch.manual_seed(0)

    manifest = build_manifest()
    manifest.to_csv(OUT / "manifest.csv", index=False)

    model = E4MultiScaleCNN().to(DEVICE)
    ckpt = torch.load(CHECKPOINT, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"] if isinstance(ckpt, dict)
                          and "model_state_dict" in ckpt else ckpt)
    model.eval()

    rows, chunk_rows = [], []
    for rec in manifest.itertuples():
        probs, loader = chunk_probs(model, rec.path)
        s = np.sort(probs)
        row = {"id": rec.id, "label": rec.label, "path": rec.path, "loader": loader,
               "n_chunks": len(probs), "p_mean": float(np.mean(probs)),
               "p_top3": float(np.mean(s[-3:])), "p_top5": float(np.mean(s[-5:]))}
        for agg, thr in THRESHOLDS.items():
            row[f"pred_{agg}"] = int(row[f"p_{agg}"] >= thr)
        rows.append(row)
        chunk_rows += [{"id": rec.id, "label": rec.label, "chunk": i, "p_fake": p}
                       for i, p in enumerate(probs)]
        print(f"{rec.id}  mean={row['p_mean']:.4f} top3={row['p_top3']:.4f} "
              f"top5={row['p_top5']:.4f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_recording_predictions.csv", index=False)
    pd.DataFrame(chunk_rows).to_csv(OUT / "per_chunk_predictions.csv", index=False)

    y = df["label"].to_numpy()
    metrics = {}
    for agg, thr in THRESHOLDS.items():
        m = point_metrics(y, df[f"p_{agg}"].to_numpy(), thr)
        (tn, fp), (fn, tp) = m["confusion_matrix_rows_true_cols_pred"]
        m["far_real_called_fake"] = fp / (fp + tn)
        m["frr_fake_called_real"] = fn / (fn + tp)
        m["bootstrap_95ci"] = bootstrap_ci(y, df[f"p_{agg}"].to_numpy(), thr)
        metrics[agg] = m

    write_json({
        "purpose": __doc__.strip(),
        "evaluation_type": "unseen-speaker test, inference only, fixed thresholds",
        "checkpoint": str(CHECKPOINT), "checkpoint_md5": md5(CHECKPOINT),
        "thresholds_fixed": THRESHOLDS,
        "positive_class": "FAKE (label 1)",
        "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()),
        "audio_profiles": manifest.groupby("label")[["codec", "sample_rate", "channels"]]
                                  .agg(lambda s: sorted(map(str, set(s)))).to_dict("index"),
        "metrics": metrics,
    }, OUT / "metrics.json")

    plot_confusions(metrics, OUT / "confusion_matrices")
    plot_roc([(AGG_NAMES[a], y, df[f"p_{a}"].to_numpy()) for a in THRESHOLDS],
             "E4 + GAN on unseen speaker S2", OUT / "roc_curve")
    plot_scores(df, OUT / "per_recording_scores")

    print()
    for agg in THRESHOLDS:
        m = metrics[agg]
        print(f"{AGG_NAMES[agg]:6s} thr={THRESHOLDS[agg]:.2f} acc={m['accuracy']:.4f} "
              f"prec={m['precision_fake']:.4f} rec={m['recall_fake']:.4f} f1={m['f1_fake']:.4f} "
              f"auc={m['roc_auc_fake']:.4f} eer={m['eer']:.4f} "
              f"FAR={m['far_real_called_fake']:.4f} FRR={m['frr_fake_called_real']:.4f} "
              f"cm={m['confusion_matrix_rows_true_cols_pred']}")


if __name__ == "__main__":
    main()
