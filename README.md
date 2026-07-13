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

### Optional — FAW maize thermal+RGB dataset

The tree data has real thermal imagery only for Palm and RT-Trees, which leaves
the thermal→health pathway thinly trained. To reinforce it, the pipeline can use
the public **Fall Army Worm (FAW) maize** dataset — real FLIR thermal + RGB with
a Healthy/infested health label.

- Source: Figshare DOI [10.6084/m9.figshare.28388018](https://doi.org/10.6084/m9.figshare.28388018), **CC BY 4.0** (cite the authors if you publish)
- Download the base paired set (`IFR.zip` + `RGB.zip`, ~668 MB), keep only the
  FLIR subfolders, and place them at:

  ```
  Treescape_Project/FAW_Maize/
  ├── IFR/Healthy (FLIR)/   ├── RGB/Healthy (FLIR)/
  └── IFR/FAW (FLIR)/       └── RGB/FAW (FLIR)/
  ```

If `FAW_Maize/` is present, preprocessing indexes it automatically. The FLIR RGB
and thermal images ship with **no pairing manifest and unrelated filenames**, so
the pipeline does not fabricate RGB↔thermal pairs — each image is a
**single-modality health sample** (the loader fills the missing modality with a
blank): thermal images train the SR/projection/thermal branch, RGB images
augment the health head. Maize is not a tree, so `species_idx` is left unknown
and masked; FAW infestation is mapped to the `Diseased` health class
(`FAW_HEALTH_IDX` in `src/config.py`). These samples are folded into the leaf
pre-training split, so `--mode pretrain` trains health on leaf **and** FAW data.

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

### Option B — Health pre-training, then joint fine-tuning (recommended)

Pre-trains the health branch on the large leaf + FAW-maize data, then fine-tunes
on the tree data. This is the strongest workflow: the tree set has only ~650
health-labeled samples, so the pretrained health features do the heavy lifting.

```bash
# Step 1: pre-train health on leaf + FAW maize (thermal + RGB)
python train.py --mode pretrain --epochs 15

# Step 2: joint fine-tuning (picks up the pretrained weights automatically)
python train.py --mode joint --epochs 25
```

### Guarding against overfitting (joint mode)

The tree set is small, so full fine-tuning of the shared backbone overfits fast
(training loss → 0 while validation health collapses). Three defaults counter
this; all are tunable:

| Flag | Default | Effect |
|------|---------|--------|
| `--backbone_lr_mult` | `0.1` | Backbone trains at 1/10th LR to protect pretrained health features. `0.0` freezes it entirely. |
| `--label_smoothing` | `0.05` | Regularizes the over-confident health head. |
| `--patience` | `6` | Early-stops when val macro-F1 stalls (best checkpoint is always kept). |

Empirically `--backbone_lr_mult 0.1` (the default) gave the best balance —
stable training, ~98% species accuracy and the top health macro-F1 — beating
both full fine-tuning (which collapsed) and a fully frozen backbone.

### Hyperparameters (src/config.py)

| Parameter | Default |
|-----------|---------|
| Batch size | 16 |
| Learning rate | 1e-4 |
| Weight decay | 1e-4 |
| Epochs | 20 |
| Optimizer | Adam + CosineAnnealingLR |

The checkpoint is selected on **health macro-F1**, not accuracy — accuracy is
inflated by the majority health class, whereas macro-F1 requires every class
(including the rare Diseased/Stressed) to work. Best weights are saved to
`treescape_best_model.pth` (not tracked by git).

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

## Evaluation

Validation reports four numbers per epoch:

- **Species accuracy** — over samples that carry a species label
- **Health accuracy** — over samples that carry a health label
- **Health macro-F1** — the checkpoint-selection metric

Health classes are imbalanced (Healthy/Stressed dominate). Plain accuracy is
easy to game by always predicting the majority class, so the best checkpoint is
chosen on **health macro-F1**, which only rises when every health class works.
Samples whose label is unknown (`-1`) are excluded from that task's loss and
metrics rather than being forced to a wrong class.

## Known limitations of the dataset

- **No paired thermal for Mango or Trunk.** `master_index.csv` only annotates
  Palm and RT-Trees. The Mango and ForTrunkDetV2 folders are indexed
  automatically for the **species** head only (health left unlabeled), so the
  thermal branch is effectively trained on Palm + RT-Trees pairs.
- **RT-Trees and Trunk are frame sequences.** Adjacent frames are near
  duplicates, so splits are grouped by physical tree / sequence position to
  avoid train→val leakage (an earlier random split leaked ~44% of val trees
  into train and inflated the reported numbers).
- **Leaf data is a different label space.** The `leaf_final_dataset_224` species
  ids (Med_Plant sub-classes, Olive, Rubber) do **not** map to the four tree
  species, so leaf pre-training is **health-only**; its species labels are
  masked out.
- **Small tree set.** After grouping, only a few hundred labeled tree images
  remain — expect the health head to stay the bottleneck.

## Device support

The model automatically selects the best available device:

- CUDA (NVIDIA GPU)
- MPS (Apple Silicon) — verified on an Apple M4 / 16 GB running this repo
- CPU (fallback)

`pin_memory` is enabled only under CUDA (it is a no-op that warns on MPS/CPU).
Adjust `NUM_WORKERS` in `src/config.py` if dataloading contends with a small
machine.

## Requirements

```
torch
torchvision
pandas
scikit-learn
Pillow
matplotlib
```
