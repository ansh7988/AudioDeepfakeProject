"""Re-score the preliminary E1-E4 models on the WaveFake val and test splits.

The original scripts (evaluate_raw.py, evaluate_fusion.py, evaluate_e3.py,
evaluate_e4.py) chose the decision threshold by maximising F1 on the TEST set.
Here the same rule (max F1 over 0.10..0.90, step 0.01) is applied to the
VALIDATION set and the resulting threshold is frozen before the test set is
scored. ROC-AUC is threshold-free and therefore unaffected. Inference only.

Output: results/wavefake_e1_e4_rescore/{val,test}_scores.csv and metrics.json
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

BASE = Path(r"E:\AudioDeepfakeProject")
sys.path.insert(0, str(BASE / "src"))
from raw_dataset import RawWaveFakeDataset
from fusion_dataset import FusionWaveFakeDataset
from raw_model import RawAudioCNN
from fusion_model import FusionCNN
from e3_model import E3RawBiGRUAttention
from e4_model import E4MultiScaleCNN
from baseline_metrics import point_metrics, write_json

OUT = BASE / "results" / "wavefake_e1_e4_rescore"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODELS = {
    "E1": ("Raw-waveform 1D CNN", RawAudioCNN, "best_raw_cnn.pt", "raw"),
    "E2": ("Raw + log-Mel fusion CNN", FusionCNN, "best_fusion_cnn.pt", "fusion"),
    "E3": ("Raw CNN + BiGRU + attention", E3RawBiGRUAttention, "best_e3.pt", "raw"),
    "E4": ("Multi-scale raw CNN", E4MultiScaleCNN, "best_e4.pt", "raw"),
}


@torch.no_grad()
def predict(model, csv, kind):
    dataset = (FusionWaveFakeDataset if kind == "fusion" else RawWaveFakeDataset)(str(csv))
    probs = []
    for batch in DataLoader(dataset, batch_size=32, shuffle=False):
        if kind == "fusion":
            logits = model(batch[0].to(DEVICE), batch[1].to(DEVICE))
        else:
            logits = model(batch[0].to(DEVICE))
        probs += torch.sigmoid(logits).flatten().cpu().tolist()
    return np.asarray(probs)


def best_f1_threshold(y, p):
    grid = np.round(np.arange(0.10, 0.91, 0.01), 2)
    scores = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    val = pd.read_csv(BASE / "results" / "val.csv")
    test = pd.read_csv(BASE / "results" / "test.csv")
    metrics = {"protocol": __doc__.strip(), "models": {}}
    for key, (name, cls, ckpt_name, kind) in MODELS.items():
        model = cls().to(DEVICE)
        ckpt = torch.load(BASE / "checkpoints" / ckpt_name, map_location=DEVICE,
                          weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        val[f"p_fake_{key}"] = predict(model, BASE / "results" / "val.csv", kind)
        test[f"p_fake_{key}"] = predict(model, BASE / "results" / "test.csv", kind)
        thr = best_f1_threshold(val.label.to_numpy(), val[f"p_fake_{key}"].to_numpy())
        thr_test_tuned = best_f1_threshold(test.label.to_numpy(), test[f"p_fake_{key}"].to_numpy())
        metrics["models"][key] = {
            "name": name, "checkpoint": ckpt_name,
            "threshold_from_validation": thr,
            "test_at_validation_threshold": point_metrics(test.label, test[f"p_fake_{key}"], thr),
            "threshold_tuned_on_test_as_in_original_scripts": thr_test_tuned,
            "test_at_test_tuned_threshold_NOT_FOR_REPORTING":
                point_metrics(test.label, test[f"p_fake_{key}"], thr_test_tuned),
        }
        m = metrics["models"][key]["test_at_validation_threshold"]
        print(f"{key} thr(val)={thr:.2f} acc={m['accuracy']:.4f} prec={m['precision_fake']:.4f} "
              f"rec={m['recall_fake']:.4f} f1={m['f1_fake']:.4f} auc={m['roc_auc_fake']:.4f} "
              f"| test-tuned thr={thr_test_tuned:.2f}", flush=True)
    val.to_csv(OUT / "val_scores.csv", index=False)
    test.to_csv(OUT / "test_scores.csv", index=False)
    write_json(metrics, OUT / "metrics.json")


if __name__ == "__main__":
    main()
