# Treescape — Tree Defects Detection

A deep learning system that classifies **tree species** and **health status** from paired RGB and thermal images. Built with a shared MobileNetV3-Small backbone, a Thermal Super-Resolution module, and a BiFPN cross-modal fusion neck.

## What it predicts

| Task | Classes |
|------|---------|
| Species | Mango · Palm · Rubber Tree · Trunk |
| Health | Healthy · Stressed · Diseased |

## Architecture

```
RGB (224×224) ──────────────────────────────► MobileNetV3 backbone ──┐
                                                                       ├─► BiFPN Fusion ─► Species head
Thermal (112×112) ─► SR module ─► Learnable Projection ─► MobileNetV3 ┘               └─► Health head
```

- **LightweightSR**: upsamples 112×112 thermal to 224×224 via PixelShuffle
- **LearnableProjection**: maps single-channel thermal to 3-channel pseudo-RGB aligned with ImageNet statistics
- **SimpleBiFPN**: fuses RGB and thermal features with learnable weights
- **Shared backbone**: MobileNetV3-Small with multi-scale feature extraction

## Project structure

```
├── src/
│   ├── config.py        # Paths and hyperparameters
│   ├── models.py        # Model architecture
│   ├── data.py          # Dataset and data loaders
│   ├── preprocess.py    # Data extraction and train/val splitting
│   └── utils.py         # Training helpers
├── train.py             # Training entry point
├── predict.py           # Error analysis visualization
├── test_single_image.py # Quick inference on a single image
└── requirements.txt
```

## Setup

### 1. Clone and create a virtual environment

```bash
git clone <repo-url>
cd tree_defects_detection
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Prepare the dataset

Place the `Treescape_Project/` folder in the project root. It must contain:

```
Treescape_Project/
├── master_index.csv
├── master_leaf_index.csv
├── Mango_Thermal/2019-02-03/
│   ├── RGB/           (or RGB.zip)
│   └── Thermal/       (or Thermal.zip)
├── Pakistan_Date_Palm_Tree/2025-04-10/
│   ├── RGB/
│   └── Thermal/
├── Rt-trees/2024-01-04/
│   ├── RGB/
│   └── Thermal/
├── ForTrunkDetV2/2022-10-11/
│   ├── RGB/
│   └── Thermal/
└── leaf_final_dataset_224/    (or leaf_final_dataset_224.zip)
```

The preprocessing step (`run_preprocessing()` inside `train.py`) auto-extracts any `.zip` archives and generates the train/val CSV splits on first run.

## Training

### Option A — Joint training (recommended)

Trains the full model on tree + leaf data simultaneously.

```bash
python train.py
```

Optional flags:

```bash
python train.py --epochs 30 --batch_size 32
python train.py --subsample 0.1    # use 10% of data for a quick smoke-test
```

### Option B — Leaf health pre-training

Pre-trains the health branch on leaf-only data, then load the weights for joint training.

```bash
# Step 1: pre-train on leaves
python train.py --mode pretrain --epochs 15

# Step 2: joint fine-tuning (picks up leaf weights automatically)
python train.py --mode joint --epochs 20
```

### Hyperparameters (src/config.py)

| Parameter | Default |
|-----------|---------|
| Batch size | 16 |
| Learning rate | 1e-4 |
| Weight decay | 1e-4 |
| Epochs | 20 |
| Optimizer | Adam + CosineAnnealingLR |

Best model weights are saved to `treescape_best_model.pth` (not tracked by git).

## Inference

### Single image

```bash
# With both RGB and thermal
python test_single_image.py --rgb path/to/rgb.jpg --thermal path/to/thermal.jpg

# RGB only (blank thermal is used as fallback)
python test_single_image.py --rgb path/to/rgb.jpg

# Use a custom model checkpoint
python test_single_image.py --rgb path/to/rgb.jpg --model path/to/checkpoint.pth
```

### Error analysis on validation set

Runs inference on the full validation split and saves a grid of misclassified samples.

```bash
python predict.py
# Outputs: error_analysis.png
```

## Device support

The model automatically selects the best available device:

- CUDA (NVIDIA GPU)
- MPS (Apple Silicon)
- CPU (fallback)

## Requirements

```
torch
torchvision
pandas
scikit-learn
Pillow
matplotlib
```
