# 🏜️ Falcon Segmentation Analyzer

**Desert Semantic Segmentation** — Pixel-level classification of desert terrain imagery into 10 distinct classes using deep learning.

> Built for **StartAThon Hackathon** by **E-Cell**

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white)
![CSS3](https://img.shields.io/badge/CSS3-1572B6?style=for-the-badge&logo=css3&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black)

---

## 🔍 What It Does

Takes a desert/off-road photograph and classifies **every pixel** into one of 10 semantic classes:

| Class | Color | Description |
|---|---|---|
| Background | ⬛ `#000000` | Unlabeled / empty areas |
| Trees | 🟩 `#228B22` | Tree trunks and canopies |
| Lush Bushes | 💚 `#00FF00` | Green, alive bushes |
| Dry Grass | 🟫 `#D2B48C` | Dried yellow grass |
| Dry Bushes | 🟤 `#8B5A2B` | Dead / dry bushes |
| Ground Clutter | 🫒 `#808000` | Debris, small objects on ground |
| Logs | 🪵 `#8B4513` | Fallen logs, wood |
| Rocks | ⬜ `#808080` | Rocks and boulders |
| Landscape | 🟠 `#A0522D` | Normal flat ground / terrain |
| Sky | 🔵 `#87CEEB` | Sky area |

---

## 🏗️ Architecture

```
Input Image (960×540 desert photo)
        │
        ▼
┌──────────────────────┐
│  DINOv2 Backbone     │  ← Pretrained vision transformer (frozen)
│  (ViT-S/14)          │
└──────────┬───────────┘
           │ Feature maps
           ▼
┌──────────────────────┐
│  Segmentation Head   │  ← Trained on desert dataset
│  (Conv layers)       │
└──────────┬───────────┘
           │
           ▼
   10-class pixel mask
   (each pixel → class ID 0-9)
           │
           ▼
   Colored segmentation map
```

---

## 📁 Project Structure

```
Falcon-Segmentation-Analyzer/
├── README.md                          ← You are here
├── .gitignore
├── train_colab.py                     ← Training script (Google Colab)
├── weights/
│   └── segmentation_head.pth          ← Trained model weights
├── frontend/
│   ├── index.html                     ← Main web application
│   ├── style.css                      ← Styling & design system
│   ├── app.js                         ← Application logic
│   └── assets/
│       ├── predictions/               ← Colored segmentation outputs
│       └── stats/                     ← Training plots & metrics
├── screenshots/                       ← Project demo screenshots
├── inference/                         ← Local inference scripts (Phase 2)
└── dataset/                           ← Training data (not in repo)
```

---

## 🚀 Quick Start

### View the Frontend

No build tools needed — just open it in a browser:

```bash
# Clone the repo
git clone https://github.com/njd07/Falcon-Segmentation-Analyzer.git
cd Falcon-Segmentation-Analyzer

# Open the frontend
open frontend/index.html
# or on Linux:
xdg-open frontend/index.html
```

### Run Model Training (Google Colab)

1. Open [Google Colab](https://colab.google.com) → New notebook
2. Set Runtime → **GPU (T4)**
3. Upload and unzip the dataset
4. Copy `train_colab.py` into a cell and run
5. Training takes ~30–45 minutes
6. Download `segmentation_head.pth` and place in `weights/`

---

## 📊 Model Performance

> *Metrics will be updated after training completes*

| Metric | Value |
|---|---|
| Mean IoU | *Pending* |
| Mean Dice | *Pending* |
| Pixel Accuracy | *Pending* |
| Epochs Trained | *Pending* |

### Per-Class IoU

| Class | IoU |
|---|---|
| Background | — |
| Trees | — |
| Lush Bushes | — |
| Dry Grass | — |
| Dry Bushes | — |
| Ground Clutter | — |
| Logs | — |
| Rocks | — |
| Landscape | — |
| Sky | — |

---

## 🖼️ Sample Results

> *Sample prediction images will be added after model training*

| Original Image | Segmentation Mask | Overlay |
|---|---|---|
| *Coming soon* | *Coming soon* | *Coming soon* |

---

## 👥 Team

| Role | Responsibility |
|---|---|
| **ML Engineer** | Model training, inference pipeline, evaluation metrics |
| **Frontend Developer** | Web UI, visualization, interactive gallery & dashboard |

---

## 🛠️ Tech Stack

- **Model Backbone**: DINOv2 ViT-S/14 (pretrained, frozen)
- **Segmentation Head**: Custom convolutional head (trained)
- **Training**: PyTorch, Google Colab (T4 GPU)
- **Frontend**: HTML5, CSS3, JavaScript, Chart.js
- **Dataset**: Off-road Segmentation Dataset (960×540, 10 classes)

---

## 📝 License

This project was built for the **StartAThon Hackathon** by E-Cell.
