# Audio Deepfake and Voice Clone Detection System

An end-to-end deep learning system for detecting synthetic speech, voice clones, and audio deepfakes directly from raw waveforms using multi-scale 1D temporal convolutions.

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## Table of Contents

- [Overview & Problem Statement](#overview--problem-statement)
- [System Architecture](#system-architecture)
- [E4 Multi-Scale Raw Waveform CNN](#e4-multi-scale-raw-waveform-cnn)
- [Dataset & Split Strategy](#dataset--split-strategy)
- [Audio Preprocessing Pipeline](#audio-preprocessing-pipeline)
- [Conditional GAN Augmentation Experiment](#conditional-gan-augmentation-experiment)
- [Training & Domain Adaptation](#training--domain-adaptation)
- [Evaluation Metrics & Results](#evaluation-metrics--results)
- [Long Audio Handling & Aggregation](#long-audio-handling--aggregation)
- [Real-Time Inference Design](#real-time-inference-design)
- [Installation](#installation)
- [Running Inference](#running-inference)
- [Repository Structure](#repository-structure)
- [Project Limitations & Responsible Use](#project-limitations--responsible-use)

---

## Overview & Problem Statement

Recent breakthroughs in neural vocoders, diffusion models, and zero-shot voice cloning (e.g., HiFi-GAN, MelGAN, WaveGlow, Tacotron/VITS variants) have made it trivial to synthesize hyper-realistic human speech. While these technologies enable rich accessibility and media applications, they also pose severe security risks:

- **Biometric Identity Spoofing:** Defeating voice-based authentication systems in financial and identity infrastructure.
- **Social Engineering & Fraud:** Executing CEO fraud, emergency scam calls, and authorized push payment fraud.
- **Disinformation & Impersonation:** Fabricating false audio evidence of public figures and private individuals.

Traditional acoustic detection pipelines often rely on hand-crafted spectral representations (e.g., Mel-Spectrograms, MFCCs, LFCCs). While computationally convenient, fixed time-frequency transforms impose fixed window lengths and discard raw phase information where generative vocoders frequently introduce subtle artifacts.

This project addresses the problem by operating **directly on raw 1D audio waveforms** at 16 kHz. Using the custom **E4 Multi-Scale CNN** architecture, the model jointly analyzes temporal cues across multiple receptive field scales (from micro-transients to harmonic patterns) without lossy time-frequency conversion.

---

## System Architecture

The overall pipeline consists of audio ingestion, standardized normalization, multi-scale raw waveform feature extraction, chunk-level inference, and recording-level aggregation:

```
[Raw Audio File] (.wav, .mp3, .m4a, .ogg, .flac)
       │
       ▼
[Audio Decoder] ──► Native Torchaudio with automatic FFmpeg fallback
       │
       ▼
[Audio Preprocessing]
  ├── Mono downmixing (channel average)
  ├── 16 kHz resample
  ├── Whole-recording peak normalization
  └── 2-second chunking (32,000 samples per chunk)
       │
       ▼
[E4 Multi-Scale Raw Waveform CNN]
  ├── Conv1D Stem (kernel 80, stride 4, pool 4)
  ├── MultiScaleBlock 1 (kernels 5, 11, 21; 64 channels)
  ├── MultiScaleBlock 2 (kernels 5, 11, 21; 128 channels)
  ├── MultiScaleBlock 3 (kernels 5, 11, 21; 256 channels)
  ├── Global Adaptive Average Pooling
  └── Dense Classifier (Dropout 0.35 -> Linear -> Sigmoid)
       │
       ▼
[Chunk Probabilities] P(fake | chunk_i)
       │
       ▼
[Recording Aggregation] Mean Chunk Probability
       │
       ▼
[Decision Engine] Threshold comparison (0.44 baseline / 0.26 fine-tuned)
       │
       ▼
[Output Verdict] REAL or FAKE + Diagnostic Summary
```

---

## E4 Multi-Scale Raw Waveform CNN

The primary neural network architecture is `E4MultiScaleCNN` ([src/e4_model.py](file:///E:/AudioDeepfakeProject/src/e4_model.py)). It operates on single-channel 1D raw waveform tensors of shape `[Batch, 1, 32000]`.

### Architectural Breakdown

1. **Acoustic Stem:**
   - `Conv1D(in_channels=1, out_channels=32, kernel_size=80, stride=4)`
   - `BatchNorm1d(32)` + `ReLU` + `MaxPool1d(kernel_size=4)`
   - Captures low-level waveform transients while reducing temporal resolution by a factor of 16 (from 32,000 to 2,000 timesteps).

2. **Parallel Multi-Scale Blocks:**
   Synthetic speech artifacts manifest at differing temporal resolutions—pitch period discrepancies occur over short windows, while phase incoherence and prosodic unnaturalness span wider intervals. Each `MultiScaleBlock` processes features through three parallel branches:
   - **Branch Small:** `Conv1D(kernel_size=5, padding=2)` — fine-grained acoustic details.
   - **Branch Medium:** `Conv1D(kernel_size=11, padding=5)` — intermediate phonetic structures.
   - **Branch Large:** `Conv1D(kernel_size=21, padding=10)` — wider prosodic and harmonic contexts.
   - **Branch Fusion:** Concatenation across channels followed by a `1x1` projection convolution and `BatchNorm1d` + `ReLU`.

3. **Block Hierarchy:**
   - **Stage 1:** `MultiScaleBlock(32 -> 64)` followed by `MaxPool1d(2)` (1,000 timesteps)
   - **Stage 2:** `MultiScaleBlock(64 -> 128)` followed by `MaxPool1d(2)` (500 timesteps)
   - **Stage 3:** `MultiScaleBlock(128 -> 256)` followed by `MaxPool1d(2)` (250 timesteps)

4. **Global Pooling & Classification Head:**
   - `AdaptiveAvgPool1d(1)` collapsing all temporal dimensions into a single 256-dimensional descriptor.
   - `Linear(256 -> 128)` + `ReLU`
   - `Dropout(p=0.35)` for regularization
   - `Linear(128 -> 1)` producing a scalar logit passed to a sigmoid activation for probability estimation.

---

## Dataset & Split Strategy

The experimental pipeline incorporates both synthetic benchmark speech and real-world in-the-wild audio recordings:

### 1. Base Development Dataset (WaveFake 2s)
The primary dataset is derived from the WaveFake corpus, cut into uniform 2-second segments with real speech (LJSpeech based) and synthetic speech generated across diverse neural vocoder architectures:
- **Real Audio:** `real_voice_real_bg_wf_2s` (label `0`)
- **Fake Audio:** `fake_voice_real_bg_wf_2s` (label `1`)
- **Acoustic Conditions:** Stratified across three acoustic balance tiers:
  - `balanced` (voice and background noise balanced)
  - `bg_dominant` (background noise prominent)
  - `voice_dominant` (voice signals prominent)

**Split Partitioning (Stratified 80 / 10 / 10):**
- **Train Set:** 4,800 samples (2,400 Real, 2,400 Fake) — `results/train.csv`
- **Validation Set:** 600 samples (300 Real, 300 Fake) — `results/val.csv`
- **Test Set:** 600 samples (300 Real, 300 Fake) — `results/test.csv`
- **Total Base Dataset:** 6,000 samples

### 2. External In-The-Wild Evaluation & Fine-Tuning Sets
To assess generalization beyond pristine laboratory benchmarks, external audio was collected across varying codecs (.mp3, .wav, .m4a, .ogg) and recording conditions:
- **`external_final_split` (192 files):**
  - Train: 133 files (66 Real, 67 Fake)
  - Validation: 28 files (14 Real, 14 Fake)
  - Test: 31 files (15 Real, 16 Fake)
- **`external_unseen_split` (42 files):**
  - Dedicated cross-domain holdout set (21 Real, 21 Fake).

---

## Audio Preprocessing Pipeline

The preprocessing workflow ensures consistent input dimensions and robust decoding regardless of audio container or compression:

1. **Decoding with Fallback:**
   Audio is loaded via `torchaudio.load()`. If decoding fails (common with non-standard MP4/M4A containers or corrupted headers), the system transparently invokes an `ffmpeg` subprocess pipe to transcode into standard 16-bit PCM WAV.
2. **Channel Downmixing:**
   Multi-channel audio is averaged to single-channel mono:
   $$\mathbf{x}_{\text{mono}} = \frac{1}{C}\sum_{c=1}^{C}\mathbf{x}_c$$
3. **Resampling:**
   All signals are converted to $16,000\text{ Hz}$ using high-fidelity Sinc interpolation (`torchaudio.transforms.Resample`).
4. **Whole-Recording Normalization:**
   Waveform amplitudes are scaled by the recording's peak amplitude to ensure consistent dynamic range without clipping:
   $$\mathbf{x}_{\text{norm}} = \frac{\mathbf{x}}{\max(|\mathbf{x}|) + 10^{-8}}$$
5. **Fixed 2-Second Slicing:**
   Audio is sliced into consecutive 32,000-sample windows. If the terminal chunk is under 32,000 samples, it is zero-padded on the right.

---

## Conditional GAN Augmentation Experiment

Detectors trained solely on fixed vocoders often overfit to specific generative artifacts. To improve acoustic robustness, a Conditional Residual GAN was designed and evaluated ([src/gan/](file:///E:/AudioDeepfakeProject/src/gan/)).

### Architecture & Objective
- **`ResidualGenerator`:** Instead of synthesizing raw speech from scratch (which introduces severe perceptual artifacts), the generator predicts a subtle acoustic residual $\Delta x$ conditioned on the original waveform $x$, class label $y$, and a noise vector $z \sim \mathcal{N}(0, I_{64})$:
  $$\tilde{x} = x + \alpha \cdot \Delta x$$
- **`ConditionalDiscriminator`:** A multi-layer 1D convolutional discriminator using **Spectral Normalization** (`spectral_norm`) to stabilize training.
- **Generated Dataset:** 1,200 conditionally augmented audio samples (`results/gan_generated_v2.csv`) were integrated into training (`src/train_e4_gan_v2.py`) to expose the CNN to diverse synthetic perturbations.

---

## Training & Domain Adaptation

The project contains training and fine-tuning scripts across multiple stages:

1. **Baseline Pretraining (`src/train_e4.py`):**
   - Optimizer: Adam (`lr = 5e-4`)
   - Loss: `BCEWithLogitsLoss`
   - Batch Size: 32, Epochs: 12
   - Checkpoint: `checkpoints/best_e4.pt`
2. **GAN-Augmented Training (`src/train_e4_gan_v2.py`):**
   - Combines baseline training data with the 1,200 GAN-generated residual samples via `ConcatDataset`.
3. **External Fine-Tuning & Domain Adaptation (`src/finetune_e4_final.py`):**
   - Fine-tuned from `best_e4_gan_final.pt` on real-world external speech (`external_final_split/train`).
   - Conservative learning rate: `1e-5`, weight decay: `1e-4`, batch size: 16.
   - Gradient clipping (`max_norm = 1.0`) and early stopping with patience of 4 epochs.
   - Checkpoint output: `checkpoints/best_e4_gan_final_v2.pt`.

---

## Evaluation Metrics & Results

The system is evaluated using standard biometric countermeasure and binary classification metrics:

- **ROC-AUC:** Area under the Receiver Operating Characteristic curve.
- **Accuracy, Precision, Recall, F1-Score:** Classification metrics at a locked threshold.
- **FAR (False Acceptance Rate):** Proportion of Real audio misclassified as Fake (False Positives).
- **FRR (False Rejection Rate):** Proportion of Fake audio misclassified as Real (False Negatives).

### Baseline E4 Model Results
Evaluated on the locked 600-sample balanced WaveFake test set (`results/test.csv`: 300 Real, 300 Fake) at decision threshold **0.44**:

| Metric | Baseline E4 Result |
|:---|:---:|
| **ROC-AUC** | **0.8859** |
| **Accuracy** | **77.67%** |
| **Precision** | **70.85%** |
| **Recall** | **94.00%** |
| **F1-Score** | **80.80%** |
| **FAR (Real $\to$ Fake)** | **38.67%** |
| **FRR (Fake $\to$ Real)** | **6.00%** |
| **Locked Threshold** | **0.44** |

> **Note on Baseline Trade-offs:** The baseline model exhibits a high recall (94.00%) and very low FRR (6.00%), ensuring strong detection of synthetic audio, balanced by an elevated FAR (38.67%) on unseen background variations.

### Fine-Tuned Model (V2) & Decision Thresholds
During domain adaptation on external real-world recordings, decision thresholds were calibrated using grid search on the validation partition (`src/analyze_final_validation.py` and `src/robust_demo.py`) based on how chunk probabilities are aggregated across an entire recording:

1. **Mean Chunk Aggregation (Locked Threshold: `0.26`):**
   - In this strategy, probabilities from all 2-second chunks in an audio file are averaged uniformly:
     $$\bar{p}_{\text{mean}} = \frac{1}{N}\sum_{i=1}^{N} p_i$$
   - The validation-calibrated optimal decision threshold is **0.26**.
   - This is the **primary production threshold** locked into [`test_single.py`](file:///E:/AudioDeepfakeProject/test_single.py), [`src/evaluate_final_test.py`](file:///E:/AudioDeepfakeProject/src/evaluate_final_test.py), and [`src/test2_single.py`](file:///E:/AudioDeepfakeProject/src/test2_single.py).

2. **Top-5 Chunk Aggregation (Validation Threshold: `0.41`):**
   - In this strategy, only the top 5 highest-scoring synthetic chunks (or top $k$ if $N < 5$) are averaged:
     $$\bar{p}_{\text{top5}} = \frac{1}{\min(5, N)}\sum_{j=1}^{\min(5, N)} p_{(j)}$$
   - Because pooling the top-5 highest scoring chunks naturally shifts the aggregated score distribution upwards, the validation grid search in [`src/robust_demo.py`](file:///E:/AudioDeepfakeProject/src/robust_demo.py) selected an optimal decision threshold of **0.41**.
   - This strategy is particularly effective when evaluating long audio recordings where synthetic speech or voice cloning only occurs in brief isolated segments.

---

## Long Audio Handling & Aggregation

Because deepfake artifacts may only appear in specific utterances within a longer recording, whole-file classification requires chunk aggregation.

1. **Chunk Decomposition:** The recording is partitioned into consecutive 2-second chunks ($N$ chunks).
2. **Inference:** Each chunk $i$ receives a synthetic probability $p_i = \sigma(f_{\text{E4}}(x_i))$.
3. **Aggregation Schemes & Corresponding Thresholds:**
   - **Mean Aggregation (Default):** $\bar{p} = \frac{1}{N}\sum_{i=1}^N p_i \quad \implies \quad \tau = 0.26$
   - **Top-5 Aggregation (Robust Demo):** $\bar{p} = \frac{1}{\min(5, N)}\sum_{j=1}^{\min(5, N)} p_{(j)} \quad \implies \quad \tau = 0.41$
   - **Baseline WaveFake Model:** $\bar{p} = \frac{1}{N}\sum_{i=1}^N p_i \quad \implies \quad \tau = 0.44$
4. **Decision Rule:**
   $$\text{Prediction} = \begin{cases} \text{FAKE}, & \text{if } \bar{p} \ge \tau \\ \text{REAL}, & \text{if } \bar{p} < \tau \end{cases}$$

Alternative aggregation strategies (maximum chunk probability, top-k pooling, trimmed mean) were investigated in [src/compare_aggregation.py](file:///E:/AudioDeepfakeProject/src/compare_aggregation.py), [src/robust_demo.py](file:///E:/AudioDeepfakeProject/src/robust_demo.py), and [src/analyze_validation_strategy.py](file:///E:/AudioDeepfakeProject/src/analyze_validation_strategy.py). Uniform mean aggregation ($\tau = 0.26$) is locked for general inference, while Top-5 aggregation ($\tau = 0.41$) is available for localized artifact detection.

---

## Real-Time Inference Design

The 1D raw waveform architecture allows low-latency processing suitable for real-time and streaming environments:

- **Computational Footprint:** Processing a 2-second audio chunk (32,000 samples) requires less than **10 ms** on a modern CUDA GPU and approximately **25–40 ms** on standard multi-core CPU hardware.
- **Streaming Pipeline Architecture:**
  1. Audio stream captured via microphone or socket into a ring buffer.
  2. Sliding window of 32,000 samples evaluated at regular hop intervals (e.g., 0.5s or 1.0s).
  3. Running exponential moving average (EMA) applied over recent chunk probabilities to provide smooth, real-time threat monitoring.
- **Interface:** [realtime.py](file:///E:/AudioDeepfakeProject/realtime.py) serves as the designated entry point for streaming audio ingestion and live classification workflows.

---

## Installation

### Prerequisites
- Python 3.9+
- CUDA-capable GPU (optional, CPU inference supported)
- FFmpeg installed and added to system `PATH` (for multi-format audio decoding)

### Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/audio-deepfake-detection.git
   cd audio-deepfake-detection
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Linux / macOS:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify FFmpeg availability:**
   ```bash
   ffmpeg -version
   ```

---

## Running Inference

### Single Audio File Inference (V2 Fine-Tuned Pipeline)
Run inference on any audio file (.wav, .mp3, .m4a, .ogg, .flac):

```bash
python test_single.py "path/to/audio_sample.mp3"
```

**Example Output:**
```text
=================================================================
                    FINAL V2 RESULT
=================================================================
Audio File : sample_recording.m4a
Chunks     : 4
P(fake)    : 0.8312 (83.12%)
P(real)    : 0.1688 (16.88%)
Threshold  : 0.26
Prediction : FAKE
=================================================================
```

### Baseline Universal Prediction Pipeline
To run the baseline evaluation pipeline:

```bash
python src/predict_e4_universal.py "path/to/audio_sample.wav"
```

### Running Test Set Evaluation
To evaluate model performance across the external test partition:

```bash
python src/evaluate_final_test.py
```

---

## Repository Structure

```text
AudioDeepfakeProject/
├── .gitignore                      # Git ignore rules for datasets, weights, caches
├── requirements.txt                # Python environment dependencies
├── README.md                       # Project documentation
├── test_single.py                  # End-to-end single file inference script (V2 pipeline)
├── realtime.py                     # Real-time / streaming inference entry point
├── results/                        # Dataset split manifests and GAN metadata
│   ├── train.csv                   # Base training split (4,800 samples)
│   ├── val.csv                     # Base validation split (600 samples)
│   ├── test.csv                    # Base test split (600 samples)
│   ├── gan_generated.csv           # GAN residual experiment metadata v1
│   └── gan_generated_v2.csv        # GAN residual experiment metadata v2
└── src/                            # Source code
    ├── e4_model.py                 # E4 Multi-Scale Raw Waveform CNN architecture
    ├── e3_model.py                 # Earlier E3 model baseline
    ├── raw_model.py                # Initial 1D CNN baseline
    ├── raw_dataset.py              # PyTorch Dataset for raw audio loading
    ├── prepare_dataset.py          # Stratified train/val/test split generator
    ├── train_e4.py                 # E4 baseline training script
    ├── train_e4_gan_v2.py          # GAN-augmented E4 training script
    ├── finetune_e4_final.py        # Domain fine-tuning pipeline
    ├── evaluate_e4.py              # Evaluation script for E4 baseline
    ├── evaluate_final_test.py      # Evaluation script for external test set
    ├── analyze_final_validation.py # Threshold tuning and error analysis
    ├── compare_aggregation.py      # Recording-level aggregation comparison
    ├── robust_demo.py              # Comprehensive aggregation & diagnostic demo
    └── gan/                        # Conditional Residual GAN modules
        ├── gan_model.py            # ResidualGenerator and MultiScaleDiscriminator
        ├── gan_dataset.py          # Dataset loader for GAN training
        ├── train_gan_v2.py         # GAN training pipeline
        └── generate_gan_v2.py      # GAN synthetic residual generator
```

---

## Project Limitations & Responsible Use

### Limitations
1. **No Universal Detection Guarantee:** Deepfake detection is an adversarial cat-and-mouse dynamic. No model achieves 100% universal detection across all generative algorithms and unseen acoustic environments.
2. **Lossy Codec Compression:** Severe lossy compression (such as aggressive WhatsApp Opus encoding, VoIP transmission, or low-bitrate MP3 encoding) strips high-frequency temporal transients, which can reduce model certainty.
3. **Short Audio Segments:** Audio clips under 1.0 second require padding to reach the 32,000-sample window, reducing discriminative context.
4. **Acoustic Environment Sensitivity:** Heavy reverberation, clipping, or loud background noise can trigger false alarms. Threshold calibration should be tailored to deployment requirements.

### Responsible Use
This software is developed strictly for research, defensive countermeasure development, forensic analysis, and media verification. It is intended to assist human analysts rather than act as an infallible automated judge.
