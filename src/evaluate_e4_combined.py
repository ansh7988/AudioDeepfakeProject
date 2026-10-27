"""Evaluate the combined-data E4 + GAN model (S1 + S2) and produce all paper figures.

Protocol:
  * Recording-level scores: mean, Top-3 and Top-5 of the 2 s chunk P(fake),
    computed with the same loader and chunking as src/evaluate_topk_final.py.
  * Thresholds for the combined model are chosen on the VALIDATION recordings
    only (maximum Youden J = TPR - FPR; ties broken towards 0.5) and then frozen.
  * The test split (old S1 test + S2 test) is scored once with those thresholds.
  * For a before/after comparison the previous final model (best_e4_gan_final_v2,
    trained on S1 only) is scored on the same test split with its published
    thresholds (0.26 / 0.41 / 0.41).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve

BASE = Path(r"E:\AudioDeepfakeProject")
sys.path.insert(0, str(BASE / "src"))
from e4_model import E4MultiScaleCNN
from baseline_metrics import point_metrics, bootstrap_ci, write_json
from codec_shortcut_diagnostic import load_audio, make_chunks, NUM_SAMPLES, md5

RUN = BASE / "results" / "e4_combined_s1_s2"
OUT = RUN / "evaluation"
COMBINED_CKPT = BASE / "checkpoints" / "best_e4_gan_combined.pt"
PREVIOUS_CKPT = BASE / "checkpoints" / "best_e4_gan_final_v2.pt"
PREVIOUS_THRESHOLDS = {"mean": 0.26, "top3": 0.41, "top5": 0.41}
AGGS = {"mean": "Mean", "top3": "Top-3", "top5": "Top-5"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BLUE, RED = "#2b6cb0", "#c53030"


def load_model(path):
    model = E4MultiScaleCNN().to(DEVICE)
    ckpt = torch.load(path, map_location=DEVICE)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    return model.eval()


@torch.no_grad()
def score(model, df):
    rows = []
    for rec in df.itertuples():
        waveform, _ = load_audio(rec.path)
        probs = [torch.sigmoid(model(c.reshape(1, 1, NUM_SAMPLES).to(DEVICE))).item()
                 for c in make_chunks(waveform)]
        s = np.sort(probs)
        rows.append({"recording_id": rec.recording_id, "speaker": rec.speaker, "label": rec.label,
                     "n_chunks": len(probs), "p_mean": float(np.mean(probs)),
                     "p_top3": float(np.mean(s[-3:])), "p_top5": float(np.mean(s[-5:])),
                     "chunk_p_fake": json.dumps([round(p, 6) for p in probs])})
    return pd.DataFrame(rows)


def youden_threshold(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    j = tpr - fpr
    cand = np.flatnonzero(np.isclose(j, j.max()))
    best = cand[np.argmin(np.abs(np.clip(thr[cand], 0, 1) - 0.5))]
    return float(min(thr[best], 1.0))


def evaluate(df, thresholds, with_ci=True):
    out = {}
    for scope, g in [("all", df), ("S1", df[df.speaker == "S1"]), ("S2", df[df.speaker == "S2"])]:
        out[scope] = {}
        for agg in AGGS:
            y, s = g.label.to_numpy(), g[f"p_{agg}"].to_numpy()
            m = point_metrics(y, s, thresholds[agg])
            (tn, fp), (fn, tp) = m["confusion_matrix_rows_true_cols_pred"]
            m["far_real_called_fake"] = fp / (fp + tn)
            m["frr_fake_called_real"] = fn / (fn + tp)
            if with_ci:
                m["bootstrap_95ci"] = bootstrap_ci(y, s, thresholds[agg])
            out[scope][agg] = m
    return out


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_split(manifest):
    t = manifest.groupby(["split", "speaker", "label"]).size().unstack(["speaker", "label"],
                                                                        fill_value=0)
    t = t.reindex(["train", "val", "test"])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    bottom = np.zeros(len(t))
    styles = {("S1", 0): (BLUE, "", "S1 REAL"), ("S1", 1): (RED, "", "S1 FAKE"),
              ("S2", 0): (BLUE, "//", "S2 REAL"), ("S2", 1): (RED, "//", "S2 FAKE")}
    for key, (color, hatch, name) in styles.items():
        vals = t[key].to_numpy() if key in t else np.zeros(len(t))
        ax.bar(t.index, vals, bottom=bottom, color=color, hatch=hatch, edgecolor="white",
               alpha=0.85 if hatch == "" else 0.55, label=name)
        for i, v in enumerate(vals):
            if v:
                ax.text(i, bottom[i] + v / 2, str(v), ha="center", va="center", fontsize=8)
        bottom += vals
    ax.set_ylabel("Recordings")
    ax.set_title("Combined external dataset split (S1 + S2)")
    ax.legend(fontsize=8)
    save(fig, "dataset_split")


def fig_training():
    h = pd.read_csv(RUN / "training_history.csv")
    ckpt = torch.load(COMBINED_CKPT, map_location="cpu")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    a.plot(h.epoch, h.train_loss, "o-", label="Train loss")
    a.plot(h.epoch, h.val_loss, "s-", label="Validation loss")
    a.set_xlabel("Epoch")
    a.set_ylabel("BCE loss")
    a.set_title("Loss")
    b.plot(h.epoch, h.train_acc, "o-", label="Train accuracy")
    b.plot(h.epoch, h.val_acc, "s-", label="Validation accuracy")
    b.plot(h.epoch, h.val_f1, "^-", label="Validation F1")
    b.set_xlabel("Epoch")
    b.set_ylabel("Score (chunk level)")
    b.set_title("Accuracy / F1")
    for ax in (a, b):
        ax.axvline(ckpt["epoch"], ls="--", color="grey", lw=1, label=f"Selected epoch ({ckpt['epoch']})")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Fine-tuning on combined S1 + S2 data")
    save(fig, "training_curves")


def fig_confusions(metrics, thresholds, scopes, name, title):
    fig, axes = plt.subplots(len(scopes), 3, figsize=(12, 3.6 * len(scopes)), squeeze=False)
    for r, scope in enumerate(scopes):
        for c, agg in enumerate(AGGS):
            ax = axes[r, c]
            sns.heatmap(np.asarray(metrics[scope][agg]["confusion_matrix_rows_true_cols_pred"]),
                        annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                        xticklabels=["REAL", "FAKE"], yticklabels=["REAL", "FAKE"],
                        annot_kws={"size": 14})
            label = {"all": "All test", "S1": "Speaker S1", "S2": "Speaker S2"}[scope]
            ax.set_title(f"{label}: {AGGS[agg]} (thr {thresholds[agg]:.2f})", fontsize=10)
            ax.set_xlabel("Predicted label")
            ax.set_ylabel("True label")
    fig.suptitle(title)
    save(fig, name)


def fig_roc(test, name, title, by="agg"):
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    if by == "agg":
        curves = [(AGGS[a], test.label, test[f"p_{a}"]) for a in AGGS]
    else:
        curves = [(n, g.label, g.p_mean) for n, g in
                  [("All test", test), ("Speaker S1", test[test.speaker == "S1"]),
                   ("Speaker S2", test[test.speaker == "S2"])]]
    from sklearn.metrics import roc_auc_score
    for n, y, s in curves:
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, lw=1.8, label=f"{n} (AUC = {roc_auc_score(y, s):.4f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="Chance")
    ax.set_xlabel("False positive rate (REAL classified as FAKE)")
    ax.set_ylabel("True positive rate (FAKE detected)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)
    save(fig, name)


def fig_aggregation(metrics):
    keys = [("accuracy", "Accuracy"), ("precision_fake", "Precision"), ("recall_fake", "Recall"),
            ("f1_fake", "F1-score"), ("roc_auc_fake", "ROC-AUC")]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    w = 0.26
    for i, agg in enumerate(AGGS):
        vals = [metrics["all"][agg][k] for k, _ in keys]
        bars = ax.bar(np.arange(len(keys)) + (i - 1) * w, vals, w, label=AGGS[agg])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(np.arange(len(keys)), [n for _, n in keys])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Aggregation comparison on the combined test set")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    save(fig, "aggregation_comparison")


def fig_scores(test, thr):
    fig, ax = plt.subplots(figsize=(8, 4))
    x0 = 0
    ticks = []
    for spk in ("S1", "S2"):
        for label, color, name in ((0, BLUE, "REAL"), (1, RED, "FAKE")):
            g = test[(test.speaker == spk) & (test.label == label)].sort_values("p_mean")
            x = np.arange(len(g)) + x0
            ax.scatter(x, g.p_mean, s=18, color=color, marker="o" if spk == "S1" else "^",
                       label=f"{spk} {name}")
            ticks.append((x0 + len(g) / 2, f"{spk}\n{name}"))
            x0 += len(g) + 3
    ax.axhline(thr, ls="--", color="grey", lw=1, label=f"Threshold ({thr:.2f}, from validation)")
    ax.set_xticks([t for t, _ in ticks], [n for _, n in ticks], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Recording-level P(fake), mean aggregation")
    ax.set_title("Per-recording test scores, combined model")
    ax.legend(fontsize=7, ncol=3, loc="center left")
    ax.grid(axis="y", alpha=0.25)
    save(fig, "per_recording_scores")


def fig_before_after(prev, comb):
    groups = [("S1", "Speaker S1 test"), ("S2", "Speaker S2 test")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, (key, kname) in zip(axes, [("accuracy", "Accuracy (mean aggregation)"),
                                       ("roc_auc_fake", "ROC-AUC (mean aggregation)")]):
        x = np.arange(len(groups))
        for i, (m, name) in enumerate([(prev, "S1-only model (final_v2)"),
                                       (comb, "Combined S1+S2 model")]):
            vals = [m[g]["mean"][key] for g, _ in groups]
            bars = ax.bar(x + (i - 0.5) * 0.35, vals, 0.35, label=name)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
        ax.set_xticks(x, [n for _, n in groups])
        ax.set_ylim(0, 1.1)
        ax.set_title(kname)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Effect of adding speaker S2 to fine-tuning")
    save(fig, "before_after_speaker")


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"{OUT} is not empty; refusing to overwrite.")
    OUT.mkdir(parents=True)
    torch.manual_seed(0)
    manifest = pd.read_csv(RUN / "split_manifest.csv")
    val_df, test_df = manifest[manifest.split == "val"], manifest[manifest.split == "test"]

    combined = load_model(COMBINED_CKPT)
    val = score(combined, val_df)
    thresholds = {a: youden_threshold(val.label, val[f"p_{a}"]) for a in AGGS}
    val.to_csv(OUT / "val_predictions_combined.csv", index=False)

    test = score(combined, test_df)
    for a in AGGS:
        test[f"pred_{a}"] = (test[f"p_{a}"] >= thresholds[a]).astype(int)
    test.to_csv(OUT / "test_predictions_combined.csv", index=False)
    metrics = evaluate(test, thresholds)

    previous = score(load_model(PREVIOUS_CKPT), test_df)
    previous.to_csv(OUT / "test_predictions_previous_final_v2.csv", index=False)
    prev_metrics = evaluate(previous, PREVIOUS_THRESHOLDS, with_ci=False)

    write_json({
        "protocol": __doc__.strip(),
        "combined_checkpoint": str(COMBINED_CKPT), "combined_checkpoint_md5": md5(COMBINED_CKPT),
        "previous_checkpoint": str(PREVIOUS_CKPT),
        "thresholds_selected_on_validation": thresholds,
        "validation_metrics_at_selected_thresholds": evaluate(val, thresholds, with_ci=False),
        "n_test": {"all": len(test), **test.groupby("speaker").size().to_dict()},
        "test_metrics_combined_model": metrics,
        "test_metrics_previous_model_published_thresholds": prev_metrics,
    }, OUT / "metrics.json")

    fig_split(manifest)
    fig_training()
    fig_confusions(metrics, thresholds, ["all"], "confusion_matrices",
                   "Combined model, combined test set")
    fig_confusions(metrics, thresholds, ["S1", "S2"], "confusion_matrices_by_speaker",
                   "Combined model, test set by speaker")
    fig_roc(test, "roc_curve", "Combined model: ROC by aggregation")
    fig_roc(test, "roc_by_speaker", "Combined model: ROC by speaker (mean)", by="speaker")
    fig_aggregation(metrics)
    fig_scores(test, thresholds["mean"])
    fig_before_after(prev_metrics, metrics)

    print("thresholds (val):", {k: round(v, 4) for k, v in thresholds.items()})
    for name, m in (("COMBINED", metrics), ("PREVIOUS final_v2", prev_metrics)):
        print(f"\n== {name}")
        for scope in ("all", "S1", "S2"):
            for agg in AGGS:
                x = m[scope][agg]
                print(f"{scope:3s} {AGGS[agg]:5s} acc={x['accuracy']:.4f} prec={x['precision_fake']:.4f} "
                      f"rec={x['recall_fake']:.4f} f1={x['f1_fake']:.4f} auc={x['roc_auc_fake']:.4f} "
                      f"eer={x['eer']:.4f} cm={x['confusion_matrix_rows_true_cols_pred']}")


if __name__ == "__main__":
    main()
