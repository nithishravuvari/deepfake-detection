# Deepfake Detection System

A deep learning system for detecting AI-generated fake media (deepfakes) in images and video frames, built with a focus on research-grade pipeline design, explainability, and cross-dataset generalization.

---

## Overview

This project implements a face-centric deepfake detection pipeline using transfer learning with EfficientNet-B0. The system extracts faces from videos using MTCNN, trains a binary classifier to distinguish real from fake faces, and produces a confidence score for each input image.

The pipeline is designed to be modular and extensible across multiple detection modalities.

**Current scope**: Image-based detection using facial artifacts.

---

## Phase 1 Results

### Model Comparison (FaceForensics++ C23 Test Set)

| Model | Test AUC | Accuracy | Precision (fake) | Recall (fake) | F1 (fake) |
|---|---|---|---|---|---|
| ResNet-50 (baseline) | 0.8305 | 75% | 0.76 | 0.71 | 0.73 |
| EfficientNet-B0 — Phase A (frozen) | 0.8949 | 82% | 0.83 | 0.81 | 0.82 |
| EfficientNet-B0 — Phase B (fine-tuned) | **0.9608** | **89%** | **0.90** | **0.87** | **0.89** |

### Cross-Dataset Generalization

The fine-tuned EfficientNet-B0 model was evaluated on Celeb-DF v2 without any retraining to measure generalization to unseen deepfake generation methods.

| Dataset | AUC | Accuracy | F1 (fake) |
|---|---|---|---|
| FaceForensics++ C23 (in-distribution) | 0.9608 | 89% | 0.89 |
| Celeb-DF v2 (cross-dataset, unseen) | 0.7967 | 74% | 0.75 |
| Generalization gap | -0.1641 | -15% | -0.14 |

The performance drop is attributable to dataset shift — Celeb-DF uses higher-quality GAN synthesis with subtler boundary artifacts compared to FF++ C23.

### Training Progression (EfficientNet-B0)

| Phase | Epochs | Val AUC | Strategy |
|---|---|---|---|
| Phase A | 15 | 0.8903 | Head only, lr=1e-4 |
| Phase B | 10 | 0.9498 | Late layers + head, lr=3e-5 |
| **Test (Phase B)** | — | **0.9608** | Evaluated on held-out test set |

---

## Key Finding — Grad-CAM Analysis

Grad-CAM visualizations reveal a consistent and interpretable attention pattern:

- **Fake faces**: Large, centrally-located hotspots concentrated on periocular regions, nose bridge, and facial boundary zones — precisely where GAN-based blending introduces synthesis artifacts.
- **Real faces**: Diffuse, peripheral attention with no coherent central focus — indicating absence of suspicious facial features.

This behavioral pattern aligns with known artifact signatures in the Deepfakes manipulation method, where face swapping creates blending boundaries at the eye-nose junction.

---

## Dataset

- **Training / Validation / Test**: FaceForensics++ C23
  - 150 real videos + 150 fake videos (Deepfakes manipulation type)
  - C23 compression (simulates social media upload quality)
  - Split: 70% train / 15% val / 15% test
  - **Video-level split** — no frame leakage across splits

- **Cross-dataset evaluation**: Celeb-DF v2
  - 100 real videos + 100 fake videos
  - Trained model evaluated zero-shot (no fine-tuning)

Datasets are not included in this repository. Access them here:
- [FaceForensics++](https://github.com/ondyari/FaceForensics)
- [Celeb-DF v2](https://github.com/yuezunli/celeb-deepfakeforensics)

---

## Architecture

```
Input face (224×224)
    → EfficientNet-B0 backbone (pretrained on ImageNet)
    → Global Average Pooling
    → Dropout(0.3)
    → Linear(1280 → 1) + Sigmoid
    → Fake probability score (0.0 – 1.0)
```

### Training Strategy

**Phase A — Head only (frozen backbone)**
- Freeze entire EfficientNet-B0 backbone
- Train only the classifier head (1,281 parameters)
- 15 epochs, lr = 1e-4, batch size = 16
- Optimizer: Adam | Loss: Binary Cross-Entropy
- Scheduler: ReduceLROnPlateau (patience=3)

**Phase B — Fine-tuning (late layers unfrozen)**
- Load best Phase A weights
- Unfreeze `features[7]`, `features[8]`, and classifier head (1,130,673 parameters)
- 10 epochs, lr = 3e-5 (3× lower than Phase A)
- Same optimizer, loss, and scheduler

### Why EfficientNet-B0 over ResNet-50

EfficientNet-B0 outperforms ResNet-50 on every metric while using a 6× smaller backbone (4M vs 24M parameters). The AUC gap of 0.064 is consistent across all evaluation settings, justifying the architecture choice for resource-constrained deployment.

---

## Repository Structure

```
deepfake-detection/
├── src/
│   ├── data/
│   │   ├── extract_frames.py     # 1fps frame extraction from videos
│   │   ├── face_detect.py        # MTCNN face detection and cropping
│   │   └── build_dataset.py      # Video-level train/val/test split
│   ├── models/
│   │   └── cnn_classifier.py     # EfficientNet-B0 and ResNet-50 backbones
│   ├── train.py                  # Phase A training loop with TensorBoard logging
│   ├── finetune.py               # Phase B fine-tuning
│   ├── evaluate.py               # Test set evaluation, confusion matrix, ROC curve
│   ├── gradcam.py                # Grad-CAM heatmap generation
│   └── cross_eval.py             # Cross-dataset generalization evaluation
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/deepfake-detection.git
cd deepfake-detection

# Create and activate virtual environment
python -m venv envi_deepfake

# Windows
.\envi_deepfake\Scripts\activate

# Linux / Mac
source envi_deepfake/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

### 1. Data Pipeline

Place raw videos in `data/raw/real/` and `data/raw/fake/` before running.

```bash
# Extract 1 frame per second from each video
python src/data/extract_frames.py

# Detect and crop faces using MTCNN
python src/data/face_detect.py

# Create video-level train/val/test splits
python src/data/build_dataset.py
```

### 2. Training

```bash
# Phase A — frozen backbone, head only
python src/train.py efficientnet

# ResNet-50 baseline for comparison
python src/train.py resnet

# Phase B — fine-tune late layers
python src/finetune.py efficientnet
```

Monitor training with TensorBoard:

```bash
tensorboard --logdir experiments/efficientnet/tensorboard
tensorboard --logdir experiments/efficientnet_finetuned/tensorboard
```

### 3. Evaluation

```bash
# Test set evaluation (confusion matrix + ROC curve saved to experiments/)
python src/evaluate.py efficientnet _finetuned

# Grad-CAM heatmaps — high confidence real and fake samples
python src/gradcam.py efficientnet

# Cross-dataset evaluation on Celeb-DF
# Place Celeb-DF videos in data/celebdf/real/ and data/celebdf/fake/ first
python src/cross_eval.py efficientnet
```

---

## Evaluation Metrics

All models are evaluated using the following metrics, with emphasis on recall for the fake class given the security context (missing a fake is more costly than a false alarm):

- **AUC-ROC** — primary ranking metric
- **Precision / Recall / F1** — per-class breakdown
- **Accuracy** — overall correctness
- **Confusion matrix** — visual breakdown of TP/FP/TN/FN

---

## Requirements

```
torch
torchvision
opencv-python
facenet-pytorch
numpy
tqdm
scikit-learn
Pillow
matplotlib
tensorboard
```

Install all with:

```bash
pip install -r requirements.txt
```

---

## Roadmap

- [x] Image-based detection (EfficientNet-B0 + ResNet-50)
- [x] Two-phase transfer learning (frozen → fine-tuned)
- [x] Grad-CAM explainability
- [x] Cross-dataset evaluation (Celeb-DF v2)
- [ ] Video-based temporal modeling (CNN + LSTM)
- [ ] Audio deepfake detection (Mel spectrogram + CNN)
- [ ] Multimodal fusion (audio-video mismatch detection)