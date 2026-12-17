# Skin Lesion Classification with ConvNeXt-Tiny

Multi-class skin lesion classification on the **HAM10000** (Human Against
Machine 10000) dataset using a fine-tuned **ConvNeXt-Tiny** backbone with
PyTorch and `timm`.

## Overview

The notebook covers the full deep learning workflow in two parts — **Training**
and **Testing**.

### Dataset

- **HAM10000** — 10,015 dermatoscopic images across 7 lesion classes:
  `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`.
- Strong class imbalance (`nv` has 6,705 images vs. `df` with 115).
- Stratified split at the metadata level:
  **7,010 train / 1,502 validation / 1,503 test**.

### Training pipeline

1. **Metadata & paths** – captions/labels joined from `HAM10000_metadata.csv`;
   images resolved across the two HAM10000 image folders.
2. **Custom PyTorch `Dataset`** + `DataLoader`.
3. **Augmentation** – resize 224×224, horizontal/vertical flips, rotation (20°),
   color jitter, ImageNet normalisation.
4. **Imbalance handling** —
   - `WeightedRandomSampler` (inverse class frequency)
   - class-weighted `CrossEntropyLoss`
5. **Model** – `timm.create_model("convnext_tiny", pretrained=True, num_classes=7)`
   (~27.8M parameters, ImageNet pre-trained).
6. **Training** – AdamW (`lr=1e-4`, `weight_decay=0.05`), cosine annealing over
   30 epochs, mixed precision (`GradScaler` + autocast), best checkpoint saved
   by validation accuracy.
7. **Evaluation & inference** – loss/accuracy curves, test-set classification
   report, and per-class sample predictions with confidence scores.

### Results

| Metric | Value |
|---|---|
| Best validation accuracy | **87.95%** |
| Test accuracy (1,503 images) | **86%** |
| Model | ConvNeXt-Tiny (27.8M params) |

## Repository structure

```
skin-lesion-classification-convnext/
└── skin_lesion_convnext.ipynb   # training + testing sections
```

## Getting started

1. Download **HAM10000** (e.g. from Kaggle) — `HAM10000_images_part_1`,
   `HAM10000_images_part_2` and `HAM10000_metadata.csv`.
2. Update `DATASET_PATH` (and paths in the Testing section) to your local
   dataset directory. The notebook was originally run on Kaggle with GPU.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the notebook top to bottom. Training the full model takes ~30 epochs on
   a GPU; the best checkpoint is saved as `best_convnext_ham10000.pth`.

> The `.pth` checkpoint is not committed to this repository.

## Tech stack

Python · PyTorch · timm · torchvision · scikit-learn · pandas · Matplotlib ·
tqdm

## Author

**M. Waqar Azeem** — [@waqarazeem17](https://github.com/waqarazeem17)
