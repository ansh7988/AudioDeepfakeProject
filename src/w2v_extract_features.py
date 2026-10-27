"""Extract frozen wav2vec 2.0 XLSR-53 features for the WaveFake train/val/test splits.

The encoder is the self-supervised pretrained facebook/wav2vec2-large-xlsr-53
checkpoint loaded offline from the local Hugging Face cache. It is NOT an
anti-spoofing model and is never updated here. For every clip we store the
time-averaged output of each of the 25 hidden-state layers (CNN projection +
24 transformer layers), shape (25, 1024), as float16. The classification head
is trained separately in src/w2v_train_head.py.
"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from pathlib import Path
import hashlib
import json
import platform
import time
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import transformers
from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor

BASE = Path(r"E:\AudioDeepfakeProject")
MODEL_NAME = "facebook/wav2vec2-large-xlsr-53"
SPLITS = ("train", "val", "test")
OUT = BASE / "results" / "wav2vec2_xlsr53_frozen" / "features"
SAMPLE_RATE = 16000
BATCH_SIZE = 16


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_audio(path):
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz, got {sr} Hz: {path}")
    audio = audio.mean(axis=1)
    if len(audio) == 0 or not np.isfinite(audio).all():
        raise ValueError(f"Empty or non-finite audio: {path}")
    return audio


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    fe = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME, local_files_only=True)
    model = Wav2Vec2Model.from_pretrained(MODEL_NAME, local_files_only=True)
    model = model.half().to(device).eval()  # eval(): no masking, no layerdrop

    meta = {
        "encoder": MODEL_NAME,
        "encoder_source": model.config._name_or_path,
        "encoder_params_millions": sum(p.numel() for p in model.parameters()) / 1e6,
        "encoder_frozen": True,
        "precision": "float16 forward pass; per-layer time mean computed in float32, stored float16",
        "input_normalization": "Wav2Vec2FeatureExtractor (zero mean, unit variance per clip)",
        "feature_shape_per_clip": [model.config.num_hidden_layers + 1, model.config.hidden_size],
        "pooling": "mean over all frames (all clips equal length, no padding)",
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "transformers": transformers.__version__,
                        "device": torch.cuda.get_device_name(0)},
        "splits": {},
    }

    for split in SPLITS:
        target = OUT / f"{split}.npz"
        if target.exists():
            raise FileExistsError(f"{target} exists; refusing to overwrite.")
        csv = BASE / "results" / f"{split}.csv"
        df = pd.read_csv(csv)
        feats = np.zeros((len(df), *meta["feature_shape_per_clip"]), dtype=np.float16)
        t0 = time.time()
        with torch.inference_mode():
            for start in range(0, len(df), BATCH_SIZE):
                paths = df["filepath"].iloc[start:start + BATCH_SIZE]
                waves = [load_audio(p) for p in paths]
                if len({len(a) for a in waves}) != 1:
                    raise ValueError("Unequal clip lengths in batch; padding not handled.")
                x = fe(waves, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_values
                out = model(x.half().to(device), output_hidden_states=True)
                hs = torch.stack(out.hidden_states, dim=1).float().mean(dim=2)
                if not torch.isfinite(hs).all():
                    raise RuntimeError(f"Non-finite features in batch starting at {start}")
                feats[start:start + len(paths)] = hs.cpu().numpy().astype(np.float16)
                if (start // BATCH_SIZE) % 50 == 0:
                    print(f"{split}: {start + len(paths)}/{len(df)}", flush=True)
        np.savez(target, features=feats, labels=df["label"].to_numpy(),
                 filepaths=df["filepath"].to_numpy(dtype=str),
                 conditions=df["condition"].to_numpy(dtype=str))
        meta["splits"][split] = {"csv": str(csv), "csv_md5": md5(csv), "n": len(df),
                                 "features_file": str(target),
                                 "seconds": round(time.time() - t0, 1)}
        print(f"{split}: done in {meta['splits'][split]['seconds']} s", flush=True)

    with open(OUT / "extraction_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
