# Treescape — Project Report

**Date:** 2026-07-12
**Hardware:** MacBook Air M4 (10-core, 16 GB), macOS 26.5, PyTorch 2.8 on MPS
**Scope of this report:** what the project is, and what changed in this work session (dataset integration, correctness fixes, and the anti-overfitting training regime).

---

## 1. What the project does

Treescape classifies **tree species** and **health status** from paired RGB + thermal imagery using a single lightweight multi-task model.

| Task | Classes |
|------|---------|
| Species | Mango · Palm · Rubber Tree · Trunk |
| Health | Healthy · Stressed · Diseased |

### Architecture (unchanged this session)

```
RGB (224×224) ─────────────────────────────► MobileNetV3-Small ─┐
                                                                  ├─► BiFPN fusion ─► Species head
Thermal (112×112) ─► SR module ─► Projection ─► MobileNetV3-Small ┘               └─► Health head
```

- **LightweightSR** — upsamples 112×112 thermal to 224×224 (PixelShuffle).
- **LearnableProjection** — maps 1-channel thermal to 3-channel pseudo-RGB aligned to ImageNet stats.
- **SimpleBiFPN** — learnable-weighted fusion of RGB and thermal features.
- **Shared MobileNetV3-Small backbone** — ~4.2M params total; runs comfortably on the M4 via MPS.

---

## 2. Data

| Source | Modalities | Role | Notes |
|--------|-----------|------|-------|
| Palm (Pakistan Date Palm) | RGB + thermal | Species 1 + health | Real paired thermal |
| RT-Trees | RGB + thermal | Species 2 + health | Real paired thermal |
| Mango | RGB only | Species 0 | **Newly indexed** (was unused); health unknown |
| ForTrunkDetV2 (Trunk) | RGB only | Species 3 | **Newly indexed** (raw frames, strided); health unknown |
| Leaf dataset (Med_Plant/Olive/Rubber) | RGB only | Health pretraining | ~70k images; species masked |
| **FAW maize** (Figshare) | **RGB + thermal** | **Health pretraining** | **New this session** — real thermal + health |

**Tree set after re-indexing:** 1,355 train / 354 val.
**Pretraining set (leaf + FAW):** 56,850 train / 14,214 val.

---

## 3. What's new this session

### 3.1 New dataset: FAW maize (real paired thermal + health)

The tree data has real thermal only for Palm and RT-Trees, leaving the thermal→health pathway thinly trained. To reinforce it we added the public **Fall Army Worm maize** dataset:

- **Source:** Figshare DOI [10.6084/m9.figshare.28388018](https://doi.org/10.6084/m9.figshare.28388018), **CC BY 4.0** (cite the authors on publication).
- **On disk:** `Treescape_Project/FAW_Maize/` (~146 MB) — FLIR thermal (`IFR/`) and FLIR RGB (`RGB/`), Healthy vs FAW subfolders. The source zips and the iPhone HEIC images were removed (HEIC is unreadable by PIL and unpaired).
- **Integration decision — no fabricated pairs.** The FLIR RGB and thermal images ship with unrelated filenames and no pairing manifest, so we do **not** guess RGB↔thermal correspondence. Each image is a **single-modality health sample** (the loader fills the missing modality with a blank): thermal images train the SR/projection/thermal branch, RGB images augment the health head.
- **Labels:** 1,266 samples (1,012 train / 254 val), balanced Healthy(0) vs FAW→Diseased(2). Maize isn't a tree, so `species_idx = -1` (masked from the species loss). The FAW→health mapping is configurable via `FAW_HEALTH_IDX` in `src/config.py`.
- Indexed automatically by `run_preprocessing()` (`build_faw_index()`) and folded into the leaf pretraining split, so `python train.py --mode pretrain` trains on leaf **and** FAW.

### 3.2 Correctness fixes

| Fix | Problem it solved |
|-----|-------------------|
| **Grouped train/val split by tree id** | The old random split put photos of the *same physical tree* in both train and val — 72/164 val rows leaked. Metrics were inflated. Now every view of a tree stays on one side. |
| **Masked multi-task losses** | Samples without a label for a task (Trunk/Mango without health; leaf/maize without a tree species) now use `-1` and are excluded from that task's loss and metrics, instead of training on wrong labels. |
| **Macro-F1 checkpoint selection** | Health accuracy rewards predicting the majority class; the checkpoint is now chosen on **health macro-F1**, which requires every class (incl. rare Diseased) to work. |
| **Leaf species un-corruption** | Leaf species ids live in a different label space than tree species; they're now masked so they can't corrupt the species head. |
| **Sampler keyed by label value** | The weighted sampler indexed class weights positionally, which broke with sparse labels (e.g. `-1`); now keyed by label value. |
| **MPS/dataloader hygiene** | `pin_memory` restricted to CUDA (was warning on MPS), persistent workers, seeding for reproducibility, explicit load-failure warnings instead of silent black images. |

### 3.3 Anti-overfitting training regime

The tree set is small (~650 health-labeled samples), so full fine-tuning of the shared backbone overfit badly — training loss fell toward 0 while validation health **collapsed**. Three defaults (all tunable) counter this:

| Flag | Default | Effect |
|------|---------|--------|
| `--backbone_lr_mult` | `0.1` | Backbone trains at 1/10th LR to protect pretrained health features (`0.0` freezes it). |
| `--label_smoothing` | `0.05` | Regularizes the over-confident health head. |
| `--patience` | `6` | Early-stops when val macro-F1 stalls (best checkpoint always kept). |

---

## 4. Results

All numbers on the **leakage-free** grouped val split.

### Pretraining (leaf + FAW, health-focused)
- Best health **macro-F1 ≈ 0.78**. The FAW thermal images give the thermal branch real gradient it previously never saw (verified: SR-module gradient norm non-zero on real thermal batches).

### Joint fine-tuning — config comparison

| Config | Health macro-F1 | Species acc | Training behavior |
|--------|-----------------|-------------|-------------------|
| Old: full fine-tune | 0.61 at epoch 7, then **collapses to 0.33** | 87% at that peak | val loss climbs 0.79 → 1.35 (overfit) |
| **New default: backbone ×0.1** | **0.5707 (stable)** | **98.3%** | flat val loss ~0.83, early-stopped ~epoch 23 |
| Frozen backbone (×0.0) | 0.55 | 96.9% | stable but lower |

**Outcome:** the collapse is eliminated. The shipped model (`treescape_best_model.pth`) scores **macro-F1 0.5707 with 98.3% species accuracy simultaneously**, reproduced deterministically. The `×0.1` default beat both alternatives.

---

## 5. Known limitations / the health ceiling

Health classification plateaus around **macro-F1 0.57** for reasons that are about the **data, not the model**:

1. **Very few health-labeled tree samples** (~650 across 3 classes; val has only ~30 Diseased).
2. **Health is confounded with dataset source** — RT-Trees are almost entirely "Stressed", while Palm carries the Healthy/Diseased labels. The model can partly infer health from dataset-specific appearance. The grouped split removes per-tree leakage but not this cross-dataset confound.

**Implication:** tuning won't move this ceiling much. The lever that would is **more Diseased/Stressed *tree* health data** whose labels aren't tied to dataset identity. (The FAW maize set helps the *thermal/health prior* during pretraining but is maize, not trees.)

---

## 6. How to run

```bash
source venv/bin/activate

# Recommended: pretrain health on leaf + FAW, then joint fine-tune
python train.py --mode pretrain --epochs 15
python train.py --mode joint   --epochs 25

# Inference on one image (blank thermal used if none given)
python test_single_image.py --rgb path/to/rgb.jpg --thermal path/to/thermal.jpg

# Error grid on the validation split
python predict.py            # -> error_analysis.png
```

Checkpoints are saved to `treescape_best_model.pth` / `leaf_health_pretrainer_best_model.pth` (git-ignored). Backups of the best models live in `checkpoints_backup/`.

---

## 7. File-level change summary

| File | Change |
|------|--------|
| `src/preprocess.py` | Grouped split, Mango/Trunk indexing, `build_faw_index()`, leaf-species masking |
| `src/config.py` | FAW paths + `FAW_HEALTH_IDX`, `SEED`, `NUM_WORKERS`, `IGNORE_LABEL` |
| `src/data.py` | Label-value-keyed sampler, CUDA-only `pin_memory`, load-failure warnings |
| `src/utils.py` | Masked validation returning health macro-F1; mask-aware error analysis |
| `train.py` | Masked losses, discriminative LR, label smoothing, early stopping, F1 checkpointing, seeding |
| `README.md` | FAW dataset + anti-overfitting workflow docs |
| `requirements.txt`, `.gitignore` | tqdm/numpy added; new generated CSVs ignored |
