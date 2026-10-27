"""Train and evaluate the classification head of the frozen wav2vec 2.0 (XLSR-53) baseline.

Input: per-layer mean-pooled features from src/w2v_extract_features.py.
Head: softmax-weighted sum over the 25 hidden-state layers -> dropout ->
Linear(1024, 256) -> ReLU -> dropout -> Linear(256, 2). Cross-entropy, label
1 = FAKE.

Protocol (test set is touched exactly once, after all choices are fixed):
  * Feature standardisation statistics come from the train split only.
  * Each (learning rate, seed) run trains on train and early-stops on val loss.
  * The learning rate is chosen by the lowest mean best-val-loss over seeds.
  * For the chosen learning rate, every seed is evaluated on test at the fixed
    threshold 0.5; we report per-seed results and mean +/- std.
  * The representative seed (figures, bootstrap CIs, main predictions) is the
    one with the lowest val loss, again a val-only choice.
Runs on CPU with fixed seeds for reproducibility.
"""
from pathlib import Path
import sys
import copy
import json
import platform
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = Path(r"E:\AudioDeepfakeProject")
RUN = BASE / "results" / "wav2vec2_xlsr53_frozen"
FEATS = RUN / "features"
OUT = RUN / "head"
sys.path.insert(0, str(BASE / "src"))
from baseline_metrics import (point_metrics, bootstrap_ci, per_condition,
                              plot_confusion, plot_roc, write_json)

LEARNING_RATES = (1e-3, 3e-4, 1e-4)
SEEDS = (0, 1, 2, 3, 4)
HIDDEN = 256
DROPOUT = 0.2
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 64
MAX_EPOCHS = 100
PATIENCE = 10
THRESHOLD = 0.5


class LayerWeightedHead(nn.Module):
    def __init__(self, n_layers, dim, hidden, dropout):
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))
        self.mlp = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, hidden), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, 2))

    def forward(self, x):  # x: (B, L, D)
        w = torch.softmax(self.layer_logits, dim=0)
        return self.mlp(torch.einsum("l,bld->bd", w, x))


def load_split(name):
    d = np.load(FEATS / f"{name}.npz")
    return (d["features"].astype(np.float32), d["labels"].astype(np.int64),
            d["filepaths"], d["conditions"])


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.softmax(model(x), dim=1)[:, 1].numpy()


def train_one(xtr, ytr, xva, yva, lr, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = LayerWeightedHead(xtr.shape[1], xtr.shape[2], HIDDEN, DROPOUT)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    gen = torch.Generator().manual_seed(seed)
    best = (float("inf"), None, -1)
    log, bad = [], 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(xtr), generator=gen)
        total = 0.0
        for i in range(0, len(xtr), BATCH_SIZE):
            b = perm[i:i + BATCH_SIZE]
            loss = F.cross_entropy(model(xtr[b]), ytr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            val_logits = model(xva)
            val_loss = F.cross_entropy(val_logits, yva).item()
            val_acc = (val_logits.argmax(1) == yva).float().mean().item()
        log.append({"lr": lr, "seed": seed, "epoch": epoch, "train_loss": total / len(xtr),
                    "val_loss": val_loss, "val_acc": val_acc})
        if val_loss < best[0] - 1e-6:
            best, bad = (val_loss, copy.deepcopy(model.state_dict()), epoch), 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best[1])
    return model, best[0], best[2], log


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"{OUT} is not empty; refusing to overwrite.")
    OUT.mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)

    xtr, ytr, _, _ = load_split("train")
    xva, yva, fva, cva = load_split("val")
    mean, std = xtr.mean(axis=0, keepdims=True), xtr.std(axis=0, keepdims=True) + 1e-6
    norm = lambda a: torch.from_numpy((a - mean) / std)
    xtr_t, xva_t = norm(xtr), norm(xva)
    ytr_t, yva_t = torch.from_numpy(ytr), torch.from_numpy(yva)

    runs, logs = {}, []
    for lr in LEARNING_RATES:
        for seed in SEEDS:
            model, vloss, epoch, log = train_one(xtr_t, ytr_t, xva_t, yva_t, lr, seed)
            runs[(lr, seed)] = (model, vloss, epoch)
            logs.extend(log)
            print(f"lr={lr:g} seed={seed}: best val loss {vloss:.4f} at epoch {epoch}", flush=True)
    pd.DataFrame(logs).to_csv(OUT / "training_log.csv", index=False)

    sel_table = {f"{lr:g}": float(np.mean([runs[(lr, s)][1] for s in SEEDS]))
                 for lr in LEARNING_RATES}
    best_lr = min(LEARNING_RATES, key=lambda lr: sel_table[f"{lr:g}"])
    rep_seed = min(SEEDS, key=lambda s: runs[(best_lr, s)][1])
    print(f"selected lr={best_lr:g} (val), representative seed={rep_seed} (val)", flush=True)

    # ---- Test set: used once, only for the val-selected configuration ----
    xte, yte, fte, cte = load_split("test")
    xte_t = norm(xte)
    pred_df = pd.DataFrame({"filepath": fte, "label": yte, "condition": cte})
    val_df = pd.DataFrame({"filepath": fva, "label": yva, "condition": cva})
    per_seed = {}
    for s in SEEDS:
        model, vloss, epoch = runs[(best_lr, s)]
        p_test, p_val = predict(model, xte_t), predict(model, xva_t)
        pred_df[f"p_fake_seed{s}"] = p_test
        val_df[f"p_fake_seed{s}"] = p_val
        w = torch.softmax(model.layer_logits.detach(), 0).numpy()
        per_seed[s] = {"best_epoch": epoch, "best_val_loss": vloss,
                       "val": point_metrics(yva, p_val, THRESHOLD),
                       "test": point_metrics(yte, p_test, THRESHOLD),
                       "layer_weights": w.round(5).tolist()}
        torch.save({"state_dict": model.state_dict(), "lr": best_lr, "seed": s,
                    "feature_mean": mean, "feature_std": std}, OUT / f"head_seed{s}.pt")

    keys = ("accuracy", "precision_fake", "recall_fake", "f1_fake", "roc_auc_fake", "eer")
    summary = {k: {"mean": float(np.mean([per_seed[s]["test"][k] for s in SEEDS])),
                   "std": float(np.std([per_seed[s]["test"][k] for s in SEEDS], ddof=1))}
               for k in keys}

    rep_col = f"p_fake_seed{rep_seed}"
    pred_df["p_fake"] = pred_df[rep_col]
    pred_df["predicted_label"] = (pred_df["p_fake"] >= THRESHOLD).astype(int)
    pred_df["predicted_class"] = np.where(pred_df["predicted_label"] == 1, "FAKE", "REAL")
    pred_df["correct"] = pred_df["predicted_label"] == pred_df["label"]
    pred_df.to_csv(OUT / "test_predictions.csv", index=False)
    val_df.to_csv(OUT / "val_predictions.csv", index=False)

    rep = per_seed[rep_seed]["test"]
    metrics = {
        "model": "wav2vec 2.0 XLSR-53 (frozen, self-supervised pretrained) + "
                 "layer-weighted MLP head trained on WaveFake train split",
        "evaluation_type": "supervised in-domain baseline (same train/val/test split as E4)",
        "positive_class": "FAKE (label 1); score = softmax(head logits)[:, 1]",
        "decision_threshold": THRESHOLD,
        "protocol": __doc__.strip(),
        "hyperparameters": {"learning_rates_searched": list(LEARNING_RATES), "seeds": list(SEEDS),
                            "hidden": HIDDEN, "dropout": DROPOUT, "optimizer": "AdamW",
                            "weight_decay": WEIGHT_DECAY, "batch_size": BATCH_SIZE,
                            "max_epochs": MAX_EPOCHS, "early_stopping_patience": PATIENCE},
        "selection_mean_best_val_loss_by_lr": sel_table,
        "selected_lr": best_lr,
        "representative_seed": rep_seed,
        "test_summary_over_seeds_mean_std": summary,
        "representative_seed_test": rep,
        "representative_seed_bootstrap_95ci": bootstrap_ci(yte, pred_df["p_fake"].to_numpy(), THRESHOLD),
        "representative_seed_per_condition": per_condition(pred_df, "p_fake", THRESHOLD),
        "per_seed": {str(s): v for s, v in per_seed.items()},
        "feature_extraction_meta": json.loads((FEATS / "extraction_meta.json").read_text()),
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "head_training_device": "cpu"},
    }
    write_json(metrics, OUT / "metrics.json")
    title = "wav2vec 2.0 XLSR-53 (frozen) + head on WaveFake test"
    plot_confusion(rep["confusion_matrix_rows_true_cols_pred"], title, OUT / "confusion_matrix")
    plot_roc([("wav2vec 2.0 XLSR-53", yte, pred_df["p_fake"].to_numpy())], title, OUT / "roc_curve")

    print(json.dumps({"selected_lr": best_lr, "representative_seed": rep_seed,
                      "summary": summary}, indent=2))
    print("representative test:", json.dumps(
        {k: rep[k] for k in keys + ("confusion_matrix_rows_true_cols_pred",)}))


if __name__ == "__main__":
    main()
