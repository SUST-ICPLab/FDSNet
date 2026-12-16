# FDSNet

A few-shot fine-grained image classification model based on Vision Transformer (ViT), combining **Guided FDS (Guided Feature Distribution Shift)** with an **FDS-based cross-attention similarity measure** (Q/K/V projections, scaled dot-product attention, and a bidirectional reconstruction distance).

## Method Overview

- **Backbone**: Vision Transformer (ViT-Base, patch16, embed_dim=768, depth=12, heads=12). Only the last two transformer blocks (`blocks.10`, `blocks.11`) and the LayerNorm are fine-tuned during training; all other layers are frozen.
- **Initial prototypical similarity**: support / query features are spatially pooled and L2-normalized, and cosine similarity yields an initial similarity used to guide the FDS transform.
- **Guided FDS**: applies multiple groups of nonlinear transformations (`nt_num` groups) to adaptively shift query and support feature distributions via push/pull.
- **Cross-attention head**: the separated features are linearly projected into Query/Key/Value embeddings, aligned bidirectionally via scaled dot-product attention, and classified from the distance `DΞ = ℏ(λ₁‖q̃^V−q̂Ξ‖² + λ₂‖s̃^V−ŝΞ‖²)` with `P(y=Ξ|q) = exp(−DΞ)/Σ exp(−DΞ)`.

## Directory Structure

```
FDSNet-main/
├── train.py                          # Training script
├── test.py                           # Evaluation script (with Gaussian verification)
├── verify_gaussian_plots.py          # Feature Gaussian-distribution verification utility
├── requirements.txt                  # Dependencies
├── datasets/
│   └── datasets_csv_5wayNshot.py     # Folder-based episode sampling dataset
└── module/
    ├── FDSNet.py                     # Core model: ViT + Guided FDS + cross-attention
    └── backbones/
        └── vision_transformer.py     # ViT implementation
```

## Installation

```bash
pip install -r requirements.txt
```

Key dependencies: `torch>=1.10.0`, `torchvision>=0.11.0`, `timm>=0.5.4`, `numpy`, `scipy`, `matplotlib`, `pillow`, `tqdm`.

On first training, the ViT-Base pretrained weights (`vit_base_patch16_224_in21k`) are downloaded automatically via `timm` and saved as `./vit_base_patch16_224_in21k.pth`. You can also pass `--vit_pretrained_path` to use an existing weight file.

## Dataset Preparation

The dataset directory is organized as follows: `train` / `val` / `test` each contain class sub-folders, and each class folder contains images of that class.

```
data/
├── train/
│   ├── class_0/
│   │   ├── img_0001.jpg
│   │   └── ...
│   └── class_1/
├── val/
│   └── ...
└── test/
    └── ...
```

Each class must contain at least `shot_num + query_num` images, and the total number of classes must be at least `way_num`.

## Training

```bash
python train.py \
    --dataset <dataset_name> \
    --dataset_dir ./data \
    --way_num 5 \
    --shot_num 5 \
    --query_num 15 \
    --epochs 1200
```

Results are saved to `./results/<dataset>_FDSNet/<way>W_<shot>S_nt<nt_num>/`, including:

- `model_best.pth.tar`: best-validated model weights;
- `train_loss.npy` / `val_acc.npy`: training loss and validation accuracy curves;
- `loss_curve.pdf` / `acc_curve.pdf`: publication-style convergence curves.

Training features: AdamW optimizer (grouped LR: backbone `5e-6` / metric head `1e-3`), `CosineAnnealingLR`, mixed precision (AMP), label-smoothing cross-entropy (eps=0.1), and early stopping (default `patience=20`).

## Evaluation

```bash
python test.py \
    --dataset <dataset_name> \
    --dataset_dir ./data \
    --model_path ./results/<...>/model_best.pth.tar \
    --way_num 5 \
    --shot_num 1 \
    --query_num 15
```

The evaluation computes mean accuracy and 95% confidence interval over multiple test episodes, and generates feature Gaussian-distribution verification plots under `./results`.

## Key Arguments

### Training (train.py)

| Argument | Default | Description |
| --- | --- | --- |
| `--dataset` | `''` | Dataset name |
| `--dataset_dir` | `./data` | Dataset root directory |
| `--way_num` | 5 | N-way classification |
| `--shot_num` | 5 | K-shot support samples |
| `--query_num` | 15 | Query samples per class |
| `--epochs` | 1200 | Number of training epochs |
| `--episode_train_num` | 100 | Episodes per training epoch |
| `--episode_val_num` | 600 | Episodes per validation phase |
| `--nt_num` | 5 | Number of nonlinear transformation groups in Guided FDS |
| `--lr_backbone` | 5e-6 | Backbone fine-tuning learning rate |
| `--lr_head` | 1e-3 | Metric head learning rate |
| `--patience` | 20 | Early stopping patience |
| `--vit_pretrained_path` | `./vit_base_patch16_224_in21k.pth` | ViT pretrained weights path |
| `--use_fds` / `--no_fds` | on | Enable / disable Guided FDS |
| `--use_cross_attention` / `--no_cross_attention` | on | Enable / disable cross-attention head |

### Evaluation (test.py)

| Argument | Default | Description |
| --- | --- | --- |
| `--model_path` | required | Path to trained model weights |
| `--shot_num` | 1 | K-shot (commonly 1-shot / 5-shot) |
| `--episode_test_num` | 1000 | Number of test episodes |
| `--testepisodeSize` | 32 | Test episode batch size |
