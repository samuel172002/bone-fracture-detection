# 🦴 FractureAI — Bone Fracture Detection with Grad-CAM

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11%2B-ee4c2c?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-ff4b4b?logo=streamlit&logoColor=white)
![EfficientNet](https://img.shields.io/badge/Model-EfficientNet--B3-blueviolet)
![License](https://img.shields.io/badge/License-CC--BY--NC--SA--4.0-green)
![CUDA](https://img.shields.io/badge/CUDA-12.8-76b900?logo=nvidia&logoColor=white)

**AI-powered musculoskeletal X-ray analysis with explainable heatmaps**

[Features](#-features) • [Demo](#-demo) • [Setup](#-setup) • [Training](#-training) • [Results](#-results) • [Architecture](#-architecture) • [Grad-CAM](#-grad-cam-explainability)

</div>

---

## 🩻 Overview

**FractureAI** is an end-to-end deep learning pipeline that classifies musculoskeletal X-rays as **Fractured** or **Non-Fractured** and generates **Grad-CAM heatmaps** to visually explain *where* in the image the model is looking — making the AI decision transparent and clinically interpretable.

Built on top of a fine-tuned **EfficientNet-B3** backbone and trained on the **FracAtlas** dataset (~4,083 X-ray images spanning hand, leg, hip, shoulder, and more), the system achieves **86% accuracy** and ships as a polished **Streamlit web app** with a dark medical UI.

> ⚠️ **Disclaimer:** This tool is for educational and assistive purposes only. It is **not a substitute** for professional medical diagnosis. Always consult a qualified radiologist.

---

## ✨ Features

| Feature | Details |
|---------|---------|
| 🔬 **EfficientNet-B3 backbone** | Pretrained on ImageNet, fine-tuned with discriminative learning rates |
| 🗺️ **Grad-CAM heatmaps** | Visual attention maps overlaid on the original X-ray |
| ⚖️ **Class imbalance handling** | Weighted random sampling to balance the 4.7:1 non-fractured:fractured ratio |
| 🎛️ **Adjustable threshold** | Slider to trade off sensitivity vs. specificity in real time |
| 💻 **GPU accelerated** | Full CUDA support, tested on RTX 5060 Laptop |
| 🌑 **Stylish dark UI** | Custom CSS Streamlit app with animated confidence bars and result cards |
| 📊 **Rich evaluation** | Confusion matrix, ROC curve, per-class metrics, AUC-ROC |

---

## 🎬 Demo

### App Interface

The Streamlit app features a dark medical-grade UI:

- **Hero banner** with model badges and description
- **Two-column image viewer** — original X-ray on the left, Grad-CAM heatmap on the right
- **Result cards** — red ⚠️ for fractures, green ✅ for clear scans
- **Animated confidence bar** with fracture probability percentage
- **Live threshold slider** that switches between sensitivity modes in real time

### Grad-CAM Heatmap Example

```
Original X-ray          Grad-CAM Overlay
┌──────────────┐        ┌──────────────┐
│              │        │  🔴🔴        │   ← High attention
│   bone img   │   →    │     🟡🔴     │   (likely fracture site)
│              │        │        🔵🔵  │   ← Low attention
└──────────────┘        └──────────────┘
  Red = high model attention | Blue = low attention
```

---

## 📁 Project Structure

```
bone-fracture-detection/
├── data/
│   └── FracAtlas/                  # Dataset (download from Kaggle)
│       ├── train/img/              # 574 fractured training images
│       ├── val/img/                # 82 fractured validation images
│       ├── test/img/               # 61 fractured test images
│       └── not fractured/img/      # 3,366 non-fractured images
├── src/
│   ├── dataset.py                  # FractureDataset, DataLoaders, WeightedRandomSampler
│   ├── model.py                    # EfficientNet-B3 with custom classifier head
│   ├── train.py                    # 2-phase training with tqdm progress bars
│   ├── evaluate.py                 # Metrics, confusion matrix, ROC curve
│   └── gradcam.py                  # Grad-CAM heatmap generation
├── app/
│   ├── app.py                      # Streamlit web app (dark medical UI)
│   └── samples/                    # Demo X-ray images
├── saved_models/
│   └── best_model.pth              # Best checkpoint (gitignored — see below)
├── outputs/
│   ├── confusion_matrix.png        # Test set confusion matrix
│   ├── roc_curve.png               # ROC curve with AUC
│   └── training_history.png        # Loss & accuracy curves
├── requirements.txt
└── README.md
```

---

## 🚀 Setup

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA 12.8+ recommended (CPU works but is slow)
- [Kaggle account](https://www.kaggle.com) for dataset download

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/bone-fracture-detection.git
cd bone-fracture-detection
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

For **GPU support** (recommended):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### 3. Download the dataset

1. Go to [FracAtlas on Kaggle](https://www.kaggle.com/datasets/shyamgupta196/fracatlas)
2. Download and extract into `data/FracAtlas/`

Or use the Kaggle CLI:
```bash
pip install kaggle
# Place your kaggle.json / access_token in ~/.kaggle/
python -m kaggle datasets download shyamgupta196/fracatlas --path data/FracAtlas
# Then unzip:
cd data/FracAtlas && unzip fracatlas.zip && cd ../..
```

Expected structure after extraction:
```
data/FracAtlas/
├── train/img/          (574 images)
├── val/img/            (82 images)
├── test/img/           (61 images)
└── not fractured/img/  (3,366 images)
```

---

## 🏋️ Training

### Run training

```bash
cd src
python train.py
```

Training runs for up to **30 epochs** with:
- **Phase 1 (epochs 1–8):** Backbone frozen, only classifier head trained (lr = 1e-3)
- **Phase 2 (epochs 9+):** Last 2 backbone blocks unfrozen with discriminative learning rates (backbone lr = 1e-5, head lr = 1e-4)
- **Early stopping:** Patience of 8 epochs on validation loss
- **Live progress bars** via tqdm showing per-batch loss & accuracy

**Example output:**
```
Device: cuda
Total images found: 4083  (fractured=717, non-fractured=3366)
Train: 2858 | Val: 612 | Test: 613
Class imbalance detected — using WeightedRandomSampler.

Epoch 01/30 [Train]: 100%|██████████| 90/90 [00:53<00:00, loss=0.5740, acc=0.6952]
Epoch 01/30 [Val  ]: 100%|██████████| 20/20 [00:11<00:00, loss=0.3925, acc=0.8399]
Epoch 01/30 | Train Loss: 0.5740  Acc: 0.6952 | Val Loss: 0.3925  Acc: 0.8399  <- best

Epoch 06/30 | Train Loss: 0.4508  Acc: 0.7880 | Val Loss: 0.3444  Acc: 0.8546  <- best
--- Unfreezing last 2 backbone blocks at epoch 9 ---
...
Early stopping at epoch 14.  Best checkpoint: saved_models/best_model.pth
```

**Training time:** ~1.5 min/epoch on RTX 5060 Laptop GPU (~20 min total)

### Hyperparameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| Batch size | 32 | |
| Initial LR (head) | 1e-3 | Frozen backbone phase |
| Fine-tune LR (head) | 1e-4 | After backbone unfreezing |
| Fine-tune LR (backbone) | 1e-5 | Discriminative LR |
| Loss | BCEWithLogitsLoss | Binary classification |
| Scheduler | ReduceLROnPlateau | factor=0.5, patience=3 |
| Early stop patience | 8 epochs | |
| Unfreeze epoch | 9 | Last 2 blocks of EfficientNet-B3 |
| Input size | 280×280 | After resize+crop |

---

## 📊 Results

### Test Set Metrics (Best Checkpoint — Epoch 6)

| Metric | Score |
|--------|-------|
| **Accuracy** | **86%** |
| **AUC-ROC** | **0.806** |
| Sensitivity (Fractured recall) | 67.6% @ threshold 0.30 |
| Specificity (Non-Fractured recall) | 82.4% @ threshold 0.30 |
| Precision (Fractured) | 64% |

> **Note on threshold:** The default threshold is set to **0.30** (Youden's optimal point) rather than 0.50. The app's slider lets you adjust this in real time to favour higher sensitivity (catch more fractures) or higher specificity (fewer false alarms).

### Per-Class Report

```
               precision    recall  f1-score   support

Non-Fractured       0.89      0.95      0.92       505
    Fractured       0.64      0.43      0.51       108

     accuracy                           0.86       613
    macro avg       0.76      0.69      0.71       613
 weighted avg       0.84      0.86      0.84       613
```

### Run evaluation

```bash
cd src
python evaluate.py
```

Outputs saved to `outputs/`:
- `confusion_matrix.png` — heatmap of true vs. predicted labels
- `roc_curve.png` — ROC curve with AUC score
- `training_history.png` — loss and accuracy curves per epoch

---

## 🏗️ Architecture

### Model: EfficientNet-B3 + Custom Head

```
Input (3 × 280 × 280)
        │
┌───────▼────────────────────────────────────────┐
│  EfficientNet-B3 Backbone (pretrained ImageNet) │
│  • Blocks 0–6: frozen (phase 1)                 │
│  • Blocks 7–8: unfrozen at epoch 9 (phase 2)    │
│  Output: 1536-dim feature vector                │
└───────────────────────────────┬────────────────┘
                                │
┌───────────────────────────────▼────────────────┐
│  Custom Classifier Head                         │
│  Dropout(0.3) → Linear(1536→512)               │
│  → ReLU → Dropout(0.2) → Linear(512→1)         │
└───────────────────────────────┬────────────────┘
                                │
                        Sigmoid → probability
                        Threshold → Fractured / Non-Fractured
```

### Data Pipeline

```
Raw X-ray (grayscale or RGB)
        │
        ▼ convert("RGB")
        ▼ Resize(300×300) → RandomResizedCrop(280×280)  [train]
          Resize(300×300) → CenterCrop(280×280)          [val/test]
        ▼ Augmentation: HorizontalFlip, Rotation(±10°), ColorJitter
        ▼ ToTensor → Normalize(ImageNet μ/σ)
        ▼
  Model input: (B × 3 × 280 × 280)
```

### Class Imbalance Handling

The FracAtlas dataset has a **4.7:1 ratio** of non-fractured to fractured images. This is handled with a **WeightedRandomSampler** that oversamples the minority fractured class during training — each class gets equal expected representation per batch without duplicating data.

---

## 🌡️ Grad-CAM Explainability

**Gradient-weighted Class Activation Mapping (Grad-CAM)** backpropagates the gradient of the predicted class score with respect to the activations of the **last convolutional block** (`model.features[-1]` in EfficientNet-B3).

The resulting per-channel weights are used to produce a spatial heatmap highlighting which regions of the X-ray most strongly influenced the model's decision.

```python
# Target layer
target_layer = [model.features[-1]]

# Grad-CAM produces a (H × W) grayscale heatmap
with GradCAM(model=model, target_layers=target_layer) as cam:
    grayscale_cam = cam(input_tensor=image_tensor)

# Overlay on original image (jet colormap)
overlay = show_cam_on_image(orig_img_np, grayscale_cam[0], use_rgb=True)
```

**Colormap interpretation:**
- 🔴 **Red / warm** → high model attention (likely fracture site)
- 🔵 **Blue / cool** → low model attention

---

## 🌐 Running the Web App

```bash
streamlit run app/app.py
```

Then open **http://localhost:8501** in your browser.

### App Features

- **Upload your own X-ray** (JPG/PNG) or use included sample images
- **Instant analysis** — prediction + Grad-CAM heatmap generated on-the-fly
- **Sensitivity slider** — adjust the decision threshold (0.10–0.90) in real time
- **Mode indicator** — automatically labels threshold as High Sensitivity / Balanced / High Specificity
- **Stat chips** — shows raw fracture probability, threshold used, and compute device

---

## 📦 Dependencies

```
torch>=2.11.0+cu128      # Deep learning framework
torchvision>=0.26.0      # EfficientNet-B3 pretrained weights
grad-cam>=1.5.5          # Grad-CAM implementation (pytorch-grad-cam)
streamlit>=1.35.0        # Web app framework
scikit-learn>=1.4.0      # Metrics (AUC-ROC, confusion matrix)
matplotlib>=3.8.0        # Plots
seaborn>=0.13.0          # Confusion matrix heatmap
Pillow>=10.0.0           # Image loading
pandas>=2.1.0            # Data handling
numpy>=1.26.0            # Numerical ops
tqdm>=4.68.0             # Progress bars
```

---

## ⚠️ Known Limitations

- **Small dataset:** ~4,083 images is modest for medical imaging — performance may degrade on out-of-distribution scanners or unusual body regions
- **Binary only:** Does not localize or characterize fracture severity (hairline vs. displaced)
- **No body-region specificity:** A single model trained on all body parts; per-region fine-tuning could improve accuracy
- **Threshold sensitivity:** At default threshold 0.30, sensitivity is 67.6% — approximately 1 in 3 fractures may be missed. Always verify with a radiologist.

---

## 🔮 Future Work

- [ ] **YOLO-based localization** — bounding box predictions for fracture sites
- [ ] **Multi-class body-region model** — separate classifiers for hand, hip, shoulder, leg
- [ ] **Uncertainty quantification** — Monte Carlo Dropout for confidence intervals
- [ ] **Deployment** — Docker + Hugging Face Spaces / AWS SageMaker
- [ ] **DICOM support** — native support for clinical DICOM format
- [ ] **Higher AUC** — ensemble of EfficientNet variants or Vision Transformer backbone

---

## 📄 License & Citation

This project uses the **FracAtlas** dataset:

```
Dataset: FracAtlas
Source:  https://www.kaggle.com/datasets/shyamgupta196/fracatlas
License: CC-BY-NC-SA-4.0
```

The code in this repository is released for **educational and non-commercial use**.

---

## 🙏 Acknowledgements

- [FracAtlas](https://www.kaggle.com/datasets/shyamgupta196/fracatlas) — dataset creators
- [pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam) — Jacob Gildenblat
- [EfficientNet](https://arxiv.org/abs/1905.11946) — Tan & Le (2019)
- [Grad-CAM](https://arxiv.org/abs/1610.02391) — Selvaraju et al. (2016)

---

<div align="center">
Made with ❤️ for educational purposes · Not for clinical use
</div>
