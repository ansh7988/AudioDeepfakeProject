"""Shared evaluation utilities for the AASIST and wav2vec 2.0 baselines.

Convention everywhere: label 0 = REAL, 1 = FAKE; scores are P(FAKE), so FAKE is
the positive class for precision/recall/F1/ROC. EER is computed from the same
ROC curve and is threshold-free. No test-set information is used to choose any
threshold: the decision threshold is passed in by the caller.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix,
)


def compute_eer(y_true, y_score):
    fpr, tpr, thr = roc_curve(y_true, y_score, pos_label=1)
    fnr = 1.0 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2.0), float(thr[i])


def point_metrics(y_true, y_score, threshold):
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)
    eer, eer_thr = compute_eer(y_true, y_score)
    return {
        "n": int(len(y_true)),
        "n_real": int((y_true == 0).sum()),
        "n_fake": int((y_true == 1).sum()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_fake": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_fake": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_fake": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc_fake": float(roc_auc_score(y_true, y_score)),
        "eer": eer,
        "eer_threshold_on_this_set_informational_only": eer_thr,
        "confusion_matrix_rows_true_cols_pred": confusion_matrix(
            y_true, y_pred, labels=[0, 1]).tolist(),
    }


def bootstrap_ci(y_true, y_score, threshold, n_boot=2000, seed=0, alpha=0.05):
    """Class-stratified percentile bootstrap over test records."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    rng = np.random.default_rng(seed)
    idx0 = np.flatnonzero(y_true == 0)
    idx1 = np.flatnonzero(y_true == 1)
    keys = ("accuracy", "precision_fake", "recall_fake", "f1_fake",
            "roc_auc_fake", "eer")
    samples = {k: [] for k in keys}
    for _ in range(n_boot):
        b = np.concatenate([rng.choice(idx0, len(idx0)), rng.choice(idx1, len(idx1))])
        m = point_metrics(y_true[b], y_score[b], threshold)
        for k in keys:
            samples[k].append(m[k])
    return {
        k: [float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))]
        for k, v in samples.items()
    } | {"_method": f"class-stratified percentile bootstrap, n_boot={n_boot}, seed={seed}"}


def per_condition(df, score_col, threshold, label_col="label", cond_col="condition"):
    out = {}
    for cond, g in df.groupby(cond_col):
        m = point_metrics(g[label_col].to_numpy(), g[score_col].to_numpy(), threshold)
        out[str(cond)] = m
    return out


def plot_confusion(cm, title, path_stem):
    plt.figure(figsize=(5.2, 4.6))
    sns.heatmap(np.asarray(cm), annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["REAL", "FAKE"], yticklabels=["REAL", "FAKE"],
                annot_kws={"size": 14})
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title(title)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(f"{path_stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close()


def plot_roc(curves, title, path_stem):
    """curves: list of (label, y_true, y_score)."""
    plt.figure(figsize=(5.2, 4.6))
    for name, y_true, y_score in curves:
        fpr, tpr, _ = roc_curve(y_true, y_score, pos_label=1)
        auc = roc_auc_score(y_true, y_score)
        plt.plot(fpr, tpr, lw=1.8, label=f"{name} (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], ls="--", lw=1, color="grey", label="Chance")
    plt.xlabel("False positive rate (REAL classified as FAKE)")
    plt.ylabel("True positive rate (FAKE detected)")
    plt.title(title)
    plt.legend(loc="lower right", fontsize=8)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(f"{path_stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close()


def write_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
