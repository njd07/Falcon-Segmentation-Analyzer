# 🏜️ Falcon Segmentation Analyzer

**Desert Semantic Segmentation** — Pixel-level classification of desert terrain imagery into 10 distinct classes using deep learning.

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
├── README.md
├── .gitignore
├── train_colab.py                     ← Training script (Google Colab)
├── weights/
│   └── segmentation_head.pth          ← Trained model weights
├── frontend/
│   ├── index.html                     ← Main web application
│   ├── style.css                      ← Styling & design system
│   ├── app.js                         ← Application logic
│   ├── package.json                   ← Dev server config
│   └── assets/
│       ├── predictions/               ← Colored segmentation outputs
│       └── stats/                     ← Training plots & metrics
└── screenshots/                       ← Project demo screenshots
```

---

## 🚀 Quick Start

```bash
# Clone the repo
git clone https://github.com/njd07/Falcon-Segmentation-Analyzer.git
cd Falcon-Segmentation-Analyzer/frontend

# Install & run
npm install
npm start
```

The site will open at **http://localhost:3000**.

---

## 📊 Model Performance

| Metric | Value |
|---|---|
| Mean IoU | **0.4626** |
| Mean Dice | **0.6591** |
| Pixel Accuracy | **82.75%** |
| Epochs Trained | **10** |

### Per-Class IoU

| Class | IoU |
|---|---|
| Background | 0.4937 |
| Trees | 0.5638 |
| Lush Bushes | 0.4698 |
| Dry Grass | 0.5656 |
| Dry Bushes | 0.3574 |
| Ground Clutter | 0.1375 |
| Logs | 0.1396 |
| Rocks | 0.2470 |
| Landscape | 0.5694 |
| Sky | **0.9501** |

---

## 🛠️ Tech Stack

- **Model Backbone**: DINOv2 ViT-S/14 (pretrained, frozen)
- **Segmentation Head**: Custom convolutional head (trained)
- **Training**: PyTorch, Google Colab (T4 GPU)
- **Frontend**: HTML5, CSS3, JavaScript, Chart.js
- **Dataset**: Off-road Segmentation Dataset (960×540, 10 classes)

---

## 📝 Credits

This project was built as part of **StartAThon** by **E-Cell, VIT Bhopal**. Hope you like it! 🚀
