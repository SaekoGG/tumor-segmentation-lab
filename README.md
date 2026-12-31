# TumorSegmentation Lab

**Deep learning for tumor localization in medical images — an experimental PyTorch benchmark.**

Comparing U-Net architectures, transfer learning, input resolutions, adaptive optimizers and loss functions on a common annotated image dataset. The goal is to investigate which configurations produce better spatial agreement with the supplied annotations, while documenting failure cases and limitations.

`Python` · `PyTorch` · `Computer Vision` · `Medical Imaging` · `Experimental Deep Learning`

[Dataset](#dataset) · [Models](#models) · [Results](#results) · [Reproduction](#reproduction) · [Limitations](#limitations)

> **Research prototype only.** Almost all provided annotations are bounding-box-like, not verified anatomical contours. This project measures agreement with localization masks; it is not intended for diagnosis or clinical decision-making.

## Results

| Best observed validation Dice | Corresponding mean IoU | Validation images | Zero-overlap images |
|:---:|:---:|:---:|:---:|
| **80.61%** | **70.80%** | **429** | **10 / 429** |

**Current leading configuration:** pretrained ResNet18 U-Net · 256 × 256 · Adamax · BCE · seed 42 · threshold 0.50. These metrics are mean per-image measurements at the original annotation resolution, not clinical accuracy or an independent test result.

![Validation Dice and IoU by loss function](docs/figures/losses.png)

### 1. Architecture and resolution

![Architecture validation benchmark](docs/figures/architectures.png)

The pretrained ResNet18 U-Net reached 80.27% mean Dice in the architecture benchmark. Increasing input resolution from 256 to 512 did not improve the observed results in these runs; the changed batch size also affects the comparison.

### 2. Optimizer ablation

| Optimizer | Mean Dice | Mean IoU |
|---|---:|---:|
| **Adamax** | **80.57%** | **70.70%** |
| RAdam | 80.34% | 70.48% |
| Adam | 80.27% | 70.44% |
| AMSGrad | 80.15% | 70.32% |
| AdamW | 79.47% | 69.54% |
| NAdam | 79.45% | 69.61% |
| Adam + L2 | 78.51% | 68.11% |

All seven configurations use the pretrained ResNet18 U-Net at 256 × 256 with the same initial learning rate of 0.001 and BCE + Dice loss. These are configuration-level comparisons, not a universal optimizer ranking.

### 3. Loss-function ablation

BCE with Adamax narrowly leads BCE + Dice (80.61% vs 80.57% Dice). The unrounded difference is only 0.036 percentage points. Focal Tversky achieves a higher mean positive pixel recall (86.91% vs 83.09% for BCE) and fewer zero-overlap images (8 vs 10), at slightly lower Dice. Repeated-seed experiments are needed to determine whether the differences are robust.

**[Full benchmark tables, charts and failure metrics](docs/RESULTS.md)** · **[CSV data](benchmarks/)** · **[Experimental protocol](docs/METHODOLOGY.md)**

## Dataset

The supplied Roboflow export metadata describes 2,146 images, COCO segmentation-format annotations, orientation correction, and resize to 640 × 640 (stretch), with no export-time augmentation. Export date: August 19, 2023. Reported dataset license: CC BY 4.0. Training-time augmentations are separate from export preprocessing.

| Split | Images | Share | Bounding-box-like annotations |
|---|---:|---:|---:|
| Training | 1,502 | 70.0% | 1,499 / 1,502 |
| Validation | 429 | 20.0% | 429 / 429 |
| Test | 215 | 10.0% | 213 / 215 |
| Total | **2,146** | 100% | **2,141 / 2,146 (99.77%)** |

The dataset audit found zero exact cross-split duplicate file groups. Patient identifiers were unavailable, so patient independence is unverified. All validation images have non-empty annotations. See [dataset provenance and limitations](docs/METHODOLOGY.md#dataset-provenance).

The raw dataset and model checkpoints are not included in this repository documentation package.

## Models

| Architecture | CLI identifier | Implementation |
|---|---|---|
| U-Net Lite | `unet-lite` | Four-level encoder-decoder, width 16 |
| U-Net Wide | `unet-wide` | Wider U-Net, width 32 |
| ResNet18 U-Net | `unet-resnet18` | Random or ImageNet encoder initialization |
| U-Net++ | `unet-plusplus` | Nested skip connections, single final head |
| Attention U-Net | `attention-unet` | Spatial attention gates on skip connections |
| TransUNet-style | `transunet` | Compact CNN–Transformer hybrid |

The last three are lightweight research implementations inspired by the respective papers, not official reproductions or pretrained paper checkpoints.

## Pipeline

```mermaid
flowchart LR
    A[COCO images and annotations] --> B[Binary masks]
    B --> C[Preprocessing and training augmentation]
    C --> D[U-Net variants]
    D --> E[Best checkpoint]
    E --> F[Original-resolution validation]
    F --> G[Dice, IoU, recall and failure analysis]
```

## Reproduction

The following commands assume the existing Windows/PowerShell project structure and a working CUDA-enabled PyTorch environment. They describe the original experimental workflow; they are not required to view the published results. See [setup and reproduction](docs/METHODOLOGY.md#reproduction) for preparation, audit, inference and benchmarking commands.

```powershell
uv pip install -r requirements-extra.txt
uv pip install -r requirements-transfer.txt
uv run --no-sync python -m unittest discover -s tests -v
```

Train a new reproduction of the leading configuration (a new output directory avoids overwriting the existing run):

```powershell
uv run --no-sync .\src\train.py --train-images .\dataset\train --train-masks .\dataset\train\masks --val-images .\dataset\valid --val-masks .\dataset\valid\masks --out .\runs\resnet18_bce_reproduction --model unet-resnet18 --pretrained --epochs 50 --batch-size 8 --image-size 256 --seed 42 --lr 0.001 --dropout 0.15 --optimizer adamax --weight-decay 0 --loss bce
```

Evaluate the existing BCE checkpoint without training:

```powershell
uv run --no-sync .\src\validate.py --checkpoint .\runs\resnet18_loss_bce\best_model.pt --images .\dataset\valid --masks .\dataset\valid\masks --out .\results\validation_bce --split valid --threshold 0.5 --samples 5
```

## Repository structure

The existing source modules and scripts are retained; this documentation adds the tracked `docs/` and `benchmarks/` assets.

```text
image-segmentation-lab/
├── src/                         # Data, models, training and evaluation
│   ├── model.py
│   ├── data.py
│   ├── train.py
│   ├── losses.py
│   ├── optimizers.py
│   ├── validate.py
│   ├── audit_dataset.py
│   ├── coco_to_masks.py
│   ├── loss_benchmark.py
│   └── robustness_benchmark.py
├── tests/                       # Unit and smoke tests
├── benchmarks/                  # Published validation CSVs
├── docs/                        # Protocol, results and figures
├── dataset/                     # Local, ignored
├── runs/                        # Local checkpoints and training histories
├── results/                     # Local evaluation outputs
├── requirements-extra.txt
├── requirements-transfer.txt
├── train_new_models.ps1
├── optimizer_benchmark.ps1
└── README.md
```

## Limitations

- The masks are almost entirely bounding-box-like. These experiments do not establish pixel-accurate tumor contour segmentation.
- Patient-level separation and clinical ground truth have not been verified. Exact-file duplicate checking is not a patient-level leakage audit.
- No negative validation cases are available; specificity and false-positive behavior on negative scans cannot be estimated from this split.
- Model selection uses a single repeatedly examined validation split. Small single-seed differences may reflect training variability and selection effects.
- The current test split has previously been used in exploratory experiments; a truly independent patient-separated evaluation is still needed.

## Roadmap

- [x] Dataset audit and COCO-to-mask pipeline
- [x] Architecture, transfer learning and resolution comparisons
- [x] Optimizer and loss-function ablations
- [x] Initial threshold analysis on the reference models
- [ ] Original-resolution evaluation of learning-rate/dropout experiments
- [ ] Matched-seed robustness for shortlisted configurations
- [ ] Freeze a configuration and threshold; report test performance with the prior-use caveat
- [ ] Independent patient-separated evaluation using precise expert annotations

## References and attribution

See [scientific references and dataset attribution](docs/METHODOLOGY.md#references). The dataset's reported CC BY 4.0 license does not automatically license the source code. Add the confirmed dataset creator/source URL and select a source-code license before public redistribution.
