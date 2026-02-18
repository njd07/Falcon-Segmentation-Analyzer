# 🏜️ Falcon Segmentation Analyzer

**Off-road Terrain Semantic Segmentation** using DINOv2 (ViT-S/14) as a frozen backbone with a ConvNeXt-style segmentation head.

> Built for the HackU Off-road Segmentation Challenge — 10-class semantic segmentation of desert/off-road terrain.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Architecture](#architecture)
- [Training Evolution & Findings](#training-evolution--findings)
- [V7: Our Best Model](#v7-our-best-model)
- [Results](#results)
- [Setup & Usage](#setup--usage)
- [Project Structure](#project-structure)

---

## Overview

The goal is to segment off-road terrain images into 10 classes: Background, Trees, Lush Bushes, Dry Grass, Dry Bushes, Ground Clutter, Logs, Rocks, Landscape, and Sky.

**Key Insight:** Mean IoU (the evaluation metric) averages across ALL 10 classes equally. This means rare classes like Logs (tiny objects) and Ground Clutter (barely visible) have the **same weight** as dominant classes like Sky and Trees. Boosting rare class IoU is the most impactful improvement.

---

## Dataset

| Split | Images | Source |
|-------|--------|--------|
| Train | ~200   | `Offroad_Segmentation_Training_Dataset/train/` |
| Val   | ~54    | `Offroad_Segmentation_Training_Dataset/val/` |
| Test  | 100    | `Offroad_Segmentation_testImages/` |

**Class Distribution (highly imbalanced):**
| Class | Pixel Coverage | Difficulty |
|-------|---------------|------------|
| Sky | ~30% | Easy |
| Trees | ~25% | Easy |
| Dry Grass | ~15% | Medium |
| Landscape | ~10% | Medium |
| Background | ~8% | Easy |
| Lush Bushes | ~5% | Medium |
| Dry Bushes | ~3% | Hard |
| Rocks | ~2% | Hard |
| Ground Clutter | ~1% | Very Hard |
| Logs | <1% | Very Hard |

---

## Architecture

```
Input Image (960×540)
    ↓  Resize to 476×266 (patch-aligned for ViT)
DINOv2 ViT-S/14 (FROZEN)
    ↓  Extract patch tokens (19×34 grid, 384-dim each)
ConvNeXt Segmentation Head (TRAINED)
    ├── Stem: Conv2d(384→128, k=7) + GELU
    ├── Block: DepthwiseConv(128, k=7) + GELU + Conv1x1(128→128) + GELU
    └── Classifier: Conv2d(128→10)
    ↓  Bilinear upsample to 476×266
10-class prediction map
```

**Why DINOv2?** Self-supervised ViT features capture rich semantic patterns without needing task-specific pretraining. The backbone is kept frozen — only the lightweight head (~330K params) is trained. This is the same approach used in the official dataset scripts.

---

## Training Evolution & Findings

We iterated through multiple training strategies. Here's what we learned:

### V1: Baseline (`train_colab.py`)
- **Architecture:** DINOv2 ViT-S/14 + ConvNeXt head
- **Loss:** CrossEntropy + Dice
- **Optimizer:** Adam (lr=1e-4)
- **Epochs:** 30
- **Result:** ~0.46 mIoU

**What worked:** The DINOv2 + ConvNeXt combo is simple and effective. Adam with CE+Dice provided stable training. Dice loss helped with class imbalance.

### V2: Augmentation & Scheduling (`train_colab_v2.py`)  
- Added color jitter, random rotation, Gaussian blur
- Added cosine annealing LR scheduler
- Added gradient clipping
- **Result:** Similar to V1 (~0.44-0.46 mIoU)

**What we learned:** Heavy augmentation didn't help much with only 10 epochs — the model needs to learn the basic patterns first before augmentation becomes useful. Over-augmenting hurt convergence.

### Experiments That Didn't Work (Deleted):
| Script | What We Tried | Why It Failed |
|--------|--------------|---------------|
| V3 | Focal + Dice + Lovász loss | Too complex for small dataset, slowed convergence |
| V4 | Multi-scale TTA only | TTA helps at inference but doesn't fix training |
| V5 | V1 + multi-scale TTA | Good inference boost, but same training plateau |
| V6 | SGD optimizer (matching official) | Adam outperformed SGD in our experiments |
| Ultimate | ASPP decoder + EMA + CRF | New architecture lost V1 weights, started from scratch at 0.05 |
| DeepLab | torchvision DeepLabV3+ | Different backbone, couldn't reuse DINOv2 features |

### Key Findings:

1. **Architecture matters less than data:** The simple ConvNeXt head works just as well as ASPP or DeepLabV3+ decoders when the backbone features (DINOv2) are strong.

2. **Rare classes are the bottleneck:** Classes like Logs (IoU ~0.00), Rocks (~0.01), and Ground Clutter (~0.00) drag down the mean IoU significantly. Boosting THESE is the highest-value improvement.

3. **The official scripts use the same approach:** We analyzed `train_segmentation.py` and `test_segmentation.py` from the dataset. They use the exact same DINOv2 + ConvNeXt architecture. The only difference is SGD vs Adam.

4. **TTA is a free lunch:** Test-Time Augmentation (averaging predictions from flipped versions) consistently gives +2-5% mIoU with zero training cost.

5. **Don't change the architecture, change the data:** Copy-Paste augmentation for rare classes was the most impactful single improvement.

---

## V7: Our Best Model

`train_v7.py` = V1 (proven baseline) + two targeted improvements:

### 1. Copy-Paste Augmentation for Rare Classes

**The Problem:** The model barely sees Logs, Rocks, Ground Clutter, and Dry Bushes. In 200 training images, some of these classes appear in only 5-10 images, with <1% pixel coverage each.

**The Solution:** 
For 70% of training images, we:
1. Pick 2-3 rare classes (Dry Bushes, Ground Clutter, Logs, Rocks)
2. Find donor images that contain those classes
3. Extract the rare class pixels from the donor
4. Paste them onto **ground-level regions only** (Background, Dry Grass, Landscape)
5. Never paste onto Sky or Trees (unrealistic)

This gives the model **~5x more rare-class pixel exposure** per epoch.

```python
RARE_CLASSES = {4, 5, 6, 7}           # Dry Bushes, Ground Clutter, Logs, Rocks
PASTE_TARGET_CLASSES = {0, 3, 5, 8}   # Background, Dry Grass, Ground Clutter, Landscape
```

### 2. Test-Time Augmentation (TTA)

At inference, we average predictions from 4 augmentations:
1. Original image
2. Horizontal flip
3. Vertical flip
4. Both flips

This smooths out prediction boundaries and improves consistency, giving a free +2-5% mIoU boost.

---

## Results

### Training Configuration
| Parameter | Value |
|-----------|-------|
| Backbone | DINOv2 ViT-S/14 (frozen) |
| Head | ConvNeXt (330K params) |
| Loss | CE + Dice |
| Optimizer | Adam (lr=1e-4, wd=1e-5) |
| Epochs | 30 |
| Batch Size | 4 |
| Resolution | 476×266 |
| Augmentation | Copy-Paste (rare classes) + H-Flip |
| Inference | 4-flip TTA |

---

## Setup & Usage

### Requirements
```
torch >= 1.12
torchvision
numpy
Pillow
matplotlib
opencv-python
tqdm
```

### Training (Google Colab recommended — needs GPU)

**Option 1: V7 (Best — Copy-Paste + TTA)**
```python
# Paste train_v7.py into a Colab cell and run
# Outputs: segmentation_head.pth, train_stats/, predictions/
```

**Option 2: V1 (Baseline)**
```python
# Paste train_colab.py into a Colab cell and run
```

### Testing / Inference

```bash
# Evaluate on validation set + generate test predictions
python test.py

# Custom paths
python test.py --model_path best_model.pth --test_dir /path/to/test

# Faster (no TTA)
python test.py --no_tta

# Skip validation (test predictions only)
python test.py --skip_val
```

**In Colab:**
```python
# Paste test.py into a cell and run
# Outputs: predictions/masks/, predictions/masks_color/, predictions/comparisons/
```

### Download Results
```python
from google.colab import files
files.download('segmentation_head.pth')
!zip -r train_stats.zip train_stats/
!zip -r predictions.zip predictions/
files.download('train_stats.zip')
files.download('predictions.zip')
```

---

## Project Structure

```
Falcon-Segmentation-Analyzer/
├── train_colab.py          # V1: Baseline training (DINOv2 + ConvNeXt)
├── train_colab_v2.py       # V2: + augmentation + cosine LR
├── train_v7.py             # V7: V1 + Copy-Paste + TTA (BEST)
├── test.py                 # Inference + evaluation script
├── segmentation_head.pth   # Trained model weights
├── README.md               # This file
│
├── inference/              # Inference code for the frontend
│   └── model.py            # Same ConvNeXt head for production use
│
├── frontend/               # Web visualization frontend
│
├── train_stats/            # Training outputs
│   ├── training_curves.png
│   ├── per_class_iou.png
│   └── training_report.txt
│
└── predictions/            # Test predictions
    ├── masks/              # Raw class ID masks (0-9)
    ├── masks_color/        # Colored RGB masks
    └── comparisons/        # Side-by-side visualizations
```

---

## Team

**Falcon Team** — HackU Off-road Segmentation Challenge

---

*Built with DINOv2 🦕 + PyTorch 🔥*
