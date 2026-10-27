"""Fine-tune E4 + GAN on the combined external dataset (speaker S1 + new speaker S2).

Split (recording level, no file copying; written to the run folder as split_manifest.csv):
  * S1 = external_final: the existing external_final_split assignment is kept
    unchanged (65/13/15 per class), so the old 30-recording test set stays a
    test set.
  * S2 = external_newspeaker (40 REAL + 40 FAKE): per class, a seeded shuffle
    assigns 20 train / 5 val / 15 test.
Training reproduces src/finetune_e4_final.py: same start checkpoint
(best_e4_gan_final.pt), loader, 2 s chunks, AdamW lr 1e-5, weight decay 1e-4,
batch 16, max 15 epochs, ReduceLROnPlateau on val F1, early stopping
(patience 4), gradient clipping 1.0, best checkpoint by chunk-level val F1.
The test split is not read here.
"""
import copy
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

BASE = Path(r"E:\AudioDeepfakeProject")
sys.path.insert(0, str(BASE / "src"))
from e4_model import E4MultiScaleCNN
from codec_shortcut_diagnostic import load_audio, make_chunks

RUN = BASE / "results" / "e4_combined_s1_s2"
START_CHECKPOINT = BASE / "checkpoints" / "best_e4_gan_final.pt"
OUTPUT_CHECKPOINT = BASE / "checkpoints" / "best_e4_gan_combined.pt"
EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac", ".m4a"}
S2_SPLIT = {"train": 20, "val": 5, "test": 15}
BATCH_SIZE = 16
EPOCHS = 15
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 1e-4
PATIENCE = 4
GRAD_CLIP = 1.0
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_manifest():
    rows = []
    for split in ("train", "val", "test"):
        for label_name, label in (("real", 0), ("fake", 1)):
            for p in sorted((BASE / "external_final_split" / split / label_name).iterdir()):
                if p.suffix.lower() in EXTENSIONS:
                    rows.append({"recording_id": f"S1_{label_name.upper()}_{p.stem}",
                                 "speaker": "S1", "label": label, "split": split, "path": str(p)})
    s2 = pd.read_csv(BASE / "results" / "newspeaker_unseen_eval" / "manifest.csv")
    rng = random.Random(SEED)
    for label in (0, 1):
        ids = sorted(s2.loc[s2.label == label, "id"])
        rng.shuffle(ids)
        bounds = np.cumsum([0, *S2_SPLIT.values()])
        for split, lo, hi in zip(S2_SPLIT, bounds[:-1], bounds[1:]):
            for rid in ids[lo:hi]:
                rows.append({"recording_id": rid, "speaker": "S2", "label": label, "split": split,
                             "path": s2.loc[s2.id == rid, "path"].item()})
    df = pd.DataFrame(rows)
    assert not df.recording_id.duplicated().any()
    return df


def chunk_tensor(df):
    xs, ys = [], []
    for rec in df.itertuples():
        waveform, _ = load_audio(rec.path)
        for chunk in make_chunks(waveform):
            xs.append(chunk.unsqueeze(0))
            ys.append(float(rec.label))
    return torch.stack(xs), torch.tensor(ys)


@torch.no_grad()
def validate(model, loader, criterion):
    model.eval()
    labels, preds, total = [], [], 0.0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        total += criterion(logits, y).item() * len(y)
        labels += y.cpu().tolist()
        preds += (torch.sigmoid(logits) >= 0.5).float().cpu().tolist()
    return {"val_loss": total / len(labels), "val_acc": accuracy_score(labels, preds),
            "val_precision": precision_score(labels, preds, zero_division=0),
            "val_recall": recall_score(labels, preds, zero_division=0),
            "val_f1": f1_score(labels, preds, zero_division=0)}


def main():
    if OUTPUT_CHECKPOINT.exists():
        raise FileExistsError(f"{OUTPUT_CHECKPOINT} exists; refusing to overwrite.")
    RUN.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    manifest = build_manifest()
    manifest.to_csv(RUN / "split_manifest.csv", index=False)
    print(manifest.groupby(["speaker", "split", "label"]).size().unstack().to_string())

    xtr, ytr = chunk_tensor(manifest[manifest.split == "train"])
    xva, yva = chunk_tensor(manifest[manifest.split == "val"])
    print(f"train chunks {len(ytr)} (fake {int(ytr.sum())}), val chunks {len(yva)}", flush=True)
    gen = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(TensorDataset(xtr, ytr), batch_size=BATCH_SIZE, shuffle=True,
                              generator=gen)
    val_loader = DataLoader(TensorDataset(xva, yva), batch_size=BATCH_SIZE)

    model = E4MultiScaleCNN()
    ckpt = torch.load(START_CHECKPOINT, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
    model.to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5,
                                                           patience=1)
    history, best_f1, bad = [], -1.0, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_sum, correct, n = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += ((torch.sigmoid(logits) >= 0.5).float() == y).sum().item()
            n += len(y)
        val = validate(model, val_loader, criterion)
        scheduler.step(val["val_f1"])
        row = {"epoch": epoch, "train_loss": loss_sum / n, "train_acc": correct / n, **val,
               "lr": optimizer.param_groups[0]["lr"]}
        history.append(row)
        print(" | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                         for k, v in row.items()), flush=True)
        if val["val_f1"] > best_f1:
            best_f1, bad = val["val_f1"], 0
            torch.save({"model_state_dict": copy.deepcopy(model.state_dict()), "epoch": epoch,
                        **val, "start_checkpoint": str(START_CHECKPOINT),
                        "split_manifest": str(RUN / "split_manifest.csv")}, OUTPUT_CHECKPOINT)
            print(f"  >>> best model saved (val F1 {best_f1:.4f})", flush=True)
        else:
            bad += 1
            if bad >= PATIENCE:
                print("early stopping", flush=True)
                break
    pd.DataFrame(history).to_csv(RUN / "training_history.csv", index=False)
    print(f"best val F1 {best_f1:.4f}; checkpoint {OUTPUT_CHECKPOINT}")


if __name__ == "__main__":
    main()
