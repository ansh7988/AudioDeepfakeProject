# VoiceVerity: Audio Deepfake and Voice Clone Detection

Detects whether a speech recording is **REAL** (bona fide) or **FAKE** (synthetic / voice clone)
from the raw waveform. The core model, **E4**, is a multi-scale 1D CNN (parallel kernels 5, 11, 21)
that scores 2-second chunks; chunk scores are aggregated per recording (mean, Top-3 or Top-5).

> **For whoever opens this repo (and their AI assistant):** start with
> [Start here](#start-here), then [Pipeline](#pipeline-and-checkpoints) and
> [Current results](#current-results). Every number below comes from a file under `results/`.

---

## Start here

1. **Python environment** (used for every result in this repo):
   Python 3.13, PyTorch 2.6.0 + CUDA 12.4, torchaudio 2.6.0, transformers 5.16 (wav2vec 2.0 only),
   scikit-learn, pandas, numpy, soundfile, matplotlib, seaborn. `ffmpeg` must be on PATH
   (used to decode `.m4a` and other formats). `requirements.txt` lists the core packages.
2. **Data and models are not in git.** They come as a separate archive
   (`VoiceVerity_data_for_sir.zip`). Unzip it so these folders sit next to `src/`:

   | Folder | Contents |
   |---|---|
   | `checkpoints/` | trained models (`.pt`); final model is `best_e4_gan_combined.pt` |
   | `external_final/` | external dataset, part 1 (93 REAL + 93 FAKE recordings) |
   | `external_newspeaker/` | external dataset, part 2 (40 REAL + 40 FAKE recordings) |
   | `dataset/wavefake_2s/` | WaveFake 2-second subset (only needed to retrain/re-evaluate E1-E4) |
   | `gan_data_v2/` | GAN-generated samples (only needed to retrain the E4 + GAN stage) |

3. **Paths are hard-coded.** Most scripts and the CSV manifests use absolute paths under
   `E:\AudioDeepfakeProject\`. Either place the project there, or update `BASE`/`ROOT` constants
   in the scripts and the `filepath`/`path` columns in the CSV manifests.
4. **Evaluation scripts refuse to overwrite existing outputs.** To re-run one, point it at a new
   output folder or move the old folder away first.

---

## Repository map

```
src/                      all code (models, datasets, training, evaluation)
  e4_model.py             E4 multi-scale raw-waveform CNN (final architecture)
  raw_model.py, fusion_model.py, e3_model.py   E1, E2, E3 preliminary models
  gan/                    conditional residual GAN used for augmentation
  baseline_metrics.py     shared metrics: accuracy, precision, recall, F1, ROC-AUC, EER, bootstrap CIs
results/
  train.csv val.csv test.csv          WaveFake split manifests (4,800 / 600 / 600)
  gan_generated_v2.csv                1,200 GAN samples (600 REAL / 600 FAKE)
  wavefake_e1_e4_rescore/             E1-E4 on WaveFake, thresholds chosen on validation
  aasist_wavefake_crossdataset_verify/   AASIST baseline (pretrained, cross-dataset)
  wav2vec2_xlsr53_frozen/             wav2vec 2.0 baseline (frozen encoder + trained head)
  codec_shortcut_diagnostic/          codec re-encoding robustness check
  newspeaker_unseen_eval/             earlier model tested on the second external part, no training
  e4_combined_s1_s2/                  FINAL model: split, training log, evaluation and plots
aasist_official/, AASIST/             official AASIST code and pretrained checkpoint
test_single.py                        single-file inference (see note in "Running")
```

---

## Datasets

**WaveFake subset** (development set for E1-E4 and GAN training)
- 6,000 clips of 2 s, 16 kHz mono: 3,000 REAL + 3,000 FAKE.
- Split (`results/*.csv`, label 0 = REAL, 1 = FAKE): train 4,800 / val 600 / test 600.
- Created by `src/prepare_dataset.py` (random stratified split by label and noise condition).

**External dataset** (fine-tuning and final test): 266 recordings, 133 REAL + 133 FAKE.
- REAL recordings: recorded with a mobile phone voice recorder.
- FAKE recordings: generated with ElevenLabs (MP3, 24 kHz, 48 kbps).
- Recording-level split in `results/e4_combined_s1_s2/split_manifest.csv`:

  | | Train | Val | Test |
  |---|---|---|---|
  | REAL | 85 | 18 | 30 |
  | FAKE | 85 | 18 | 30 |
  | Total | 170 | 36 | 60 |

  In the manifest, `S1` = `external_final/` (its earlier split is kept unchanged) and
  `S2` = `external_newspeaker/` (split 20 / 5 / 15 per class, seed 42).

---

## Pipeline and checkpoints

| Stage | Script | Output checkpoint |
|---|---|---|
| E1 raw 1D CNN | `src/train_raw.py` | `best_raw_cnn.pt` |
| E2 raw + log-Mel fusion | `src/train_fusion.py` | `best_fusion_cnn.pt` |
| E3 raw CNN + BiGRU + attention | `src/train_e3.py` | `best_e3.pt` |
| E4 multi-scale CNN | `src/train_e4.py` | `best_e4.pt` |
| E4 + GAN augmentation | `src/train_e4_gan_v2.py` | `best_e4_gan_v2.pt` |
| Earlier external fine-tuning stages | `src/finetune_e4_gan_external.py`, `src/finetune_e4_gan_unseen.py` | `best_e4_gan_external.pt`, `best_e4_gan_unseen.pt` |
| Intermediate external fine-tuning | script not preserved in the repo | `best_e4_gan_final.pt` |
| Previous final model (part 1 only) | `src/finetune_e4_final.py` | `best_e4_gan_final_v2.pt` |
| **Final model (all 266 recordings)** | `src/finetune_e4_combined.py` | **`best_e4_gan_combined.pt`** |

Final fine-tuning settings (`src/finetune_e4_combined.py`): start from `best_e4_gan_final.pt`,
binary cross-entropy, AdamW, learning rate 1e-5, weight decay 1e-4, batch 16 (2 s chunks),
max 15 epochs, ReduceLROnPlateau (factor 0.5) on validation F1, early stopping patience 4,
gradient clipping 1.0, seed 42. Best epoch: 8.

**Recording-level inference:** decode (torchaudio, ffmpeg fallback) -> mono -> 16 kHz ->
peak-normalise the whole recording -> 2 s chunks (last chunk zero-padded) -> P(fake) per chunk ->
aggregate -> compare with threshold.

**Thresholds for the final model** (chosen on the validation recordings, Youden J):
mean **0.43**, Top-3 **0.65**, Top-5 **0.53**.
(The previous model `best_e4_gan_final_v2.pt` used mean 0.26 and Top-3/Top-5 0.41.)

---

## Current results

**WaveFake test set, 600 clips** (thresholds chosen on validation;
`results/wavefake_e1_e4_rescore/`, `results/aasist_wavefake_crossdataset_verify/`,
`results/wav2vec2_xlsr53_frozen/head/`)

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| E1 raw CNN | 0.45 | 72.33% | 65.16% | 96.00% | 77.63% | 0.8471 |
| E2 fusion CNN | 0.43 | 67.33% | 60.70% | 98.33% | 75.06% | 0.8032 |
| E3 CNN + BiGRU + attention | 0.50 | 71.67% | 64.38% | 97.00% | 77.39% | 0.8314 |
| **E4 multi-scale CNN** | 0.44 | **77.67%** | 70.85% | 94.00% | **80.80%** | **0.8859** |
| wav2vec 2.0 XLSR-53 (frozen) + head | 0.50 | 74.17% | 74.09% | 74.33% | 74.21% | 0.8746 |
| AASIST (ASVspoof 2019 LA, no WaveFake training) | 0.50 | 49.17% | 49.40% | 68.67% | 57.46% | 0.4975 |

wav2vec 2.0: the row is the validation-selected run; mean of 5 seeds is 74.70% accuracy,
0.8724 ROC-AUC. AASIST is a cross-dataset evaluation, so near-chance results here say nothing
about AASIST in general.

**Final external test set, 60 recordings (30 REAL / 30 FAKE), final model**
(`results/e4_combined_s1_s2/evaluation/metrics.json`)

| Aggregation | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Mean | 0.43 | 100% | 100% | 100% | 100% | 1.0000 |
| Top-3 | 0.65 | 98.33% | 100% | 96.67% | 98.31% | 0.9978 |
| Top-5 | 0.53 | 98.33% | 100% | 96.67% | 98.31% | 1.0000 |

The single Top-3/Top-5 error is one FAKE recording (3 chunks long) with P(fake) = 0.5163.
With 60 test recordings, 60/60 correct has an exact 95% confidence interval of 94.0-100%.

**Other checks**
- Codec robustness (`results/codec_shortcut_diagnostic/`): re-encoding the test recordings into
  MP3 / Opus / AAC barely changed scores (mean change about 0.01), so file format is not what the
  model relies on.
- New-recordings test without training (`results/newspeaker_unseen_eval/`): the previous model
  (`best_e4_gan_final_v2.pt`) scored only 46.25% accuracy (ROC-AUC 0.461) on the 80 recordings of
  `external_newspeaker/` before they were used for training. Adding them to fine-tuning produced the
  final model above.

---

## Running

**Re-create the final model's evaluation** (writes to `results/e4_combined_s1_s2/evaluation/`;
move the existing folder away first):
```
python src/evaluate_e4_combined.py
```

**Single recording:** `python test_single.py <audio file>`
Note: `test_single.py` and `src/test2_single.py` still load the previous model
`best_e4_gan_final_v2.pt` with threshold 0.26. To use the final model, change the checkpoint to
`checkpoints/best_e4_gan_combined.pt` and the mean threshold to 0.43.

**Baselines:** `src/verify_aasist_wavefake.py` (AASIST), `src/w2v_extract_features.py` then
`src/w2v_train_head.py` (wav2vec 2.0; needs the cached `facebook/wav2vec2-large-xlsr-53` model).

---

## Known limitations

- Small final test set (60 recordings) and a single FAKE generator (ElevenLabs); results may not
  transfer to other generators, devices or speakers.
- WaveFake split: many test clips share the same source sentence as training clips, so E1-E4
  WaveFake numbers may be optimistic.
- Seven test recordings of `external_final/` appeared in the training data of an earlier ancestor
  checkpoint (`best_e4_gan_unseen.pt`); removing them leaves the results unchanged.

---

## Git rules for this repo

Not committed (see `.gitignore`): datasets, audio, `checkpoints/*.pt`, `voice-deepfake/` (local
venv) and cached wav2vec features (`*.npz`).
