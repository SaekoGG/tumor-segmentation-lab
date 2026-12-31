# Experimental methodology

## Dataset provenance

Source: dataset export information supplied by the project owner; Roboflow, export date August 19, 2023, project title `TumorSegmentation`, reported CC BY 4.0 license. The specific public dataset URL and original creator were not provided. Confirm both, record required attribution and any changes before publishing dataset files or example scans. See [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/). Do not publish patient-identifying material or assume the reported license resolves privacy obligations.

The provided audit output is:

| Split | Images | Annotations | Bounding-box-like | RLE | Missing images |
|---|---:|---:|---:|---:|---:|
| train | 1502 | 1502 | 1499 | 0 | 0 |
| valid | 429 | 429 | 429 | 0 | 0 |
| test | 215 | 215 | 213 | 0 | 0 |

Exact duplicate groups across splits: 0. Patient independence: not verified. A box-like polygon audit is a heuristic; it does not certify anatomical correctness, de-identification or patient independence. The export's stretched resize can alter aspect ratios.

## Experimental protocol

- All architectures receive one grayscale channel and output binary logits. Images are resized to the chosen model input size; prediction outputs are mapped back to original annotation resolution for published comparisons.
- Baseline training uses Adam, BCE plus soft Dice, a validation Dice-based learning-rate scheduler, early stopping and a best checkpoint. Original historical settings and model-specific variations are retained.
- Optimizer and loss ablations use a pretrained ResNet18 U-Net, 256 × 256, batch size 8, initial learning rate 0.001, dropout 0.15, seed 42, up to 50 epochs, and a default probability threshold of 0.50 for validation. The loss ablation fixes Adamax and weight decay 0. The optimizer ablation fixes BCE + Dice; Adam + L2 and AdamW use a weight decay coefficient of 0.0001, and other settings use zero.
- Focal loss settings: alpha 0.75 for foreground, gamma 2.0. Tversky coefficients: alpha 0.3 for soft false positives, beta 0.7 for soft false negatives. The implemented focal-Tversky exponent is 0.75. These settings are experimental, not claimed optimal.
- The architecture study changes some factors together (e.g. resolution and batch size); it cannot establish isolated causal effects. The new architectures are compact variants, not exact paper reproductions.
- All published comparisons are at original annotation resolution on 429 validation images. In-training validation at model resolution is different; do not merge those scores into these comparisons.

## Metrics

For individual binary predicted/annotation masks, with TP, FP and FN referring to pixels:

- Dice = 2TP / (2TP + FP + FN).
- IoU = TP / (TP + FP + FN).
- Pixel recall = TP / (TP + FN), computed on positive annotations.
- Pixel precision = TP / (TP + FP), averaged where defined.
- Zero overlap = number of positive images with no intersection between predicted and annotated masks (includes empty predictions).
- Small-area analysis = 32 validation images with annotation area up to 1% of image area.

The published means are per-image means, not global pixel counts. Recall is not patient-level sensitivity. No specificity estimate is justified by the exclusively positive validation population. Dice and IoU are agreement scores, not diagnostic accuracy.

## Reproduction

These instructions assume the existing project source and Windows PowerShell, with a CUDA-enabled PyTorch installation. Preserve your working installation; use the [PyTorch installation instructions](https://pytorch.org/get-started/locally/) to choose the appropriate build if setting up a new machine. Exact dependency versions have not been supplied; capture them from the working environment before releasing a reproducibility manifest.

```powershell
uv pip install -r requirements-extra.txt
uv pip install -r requirements-transfer.txt
uv run --no-sync python -m unittest discover -s tests -v
```

### Data preparation and audit

The original Roboflow COCO export is not included. Organize the authorized images and `_annotations.coco.json` under `dataset/train`, `dataset/valid` and `dataset/test`. If masks have not been generated, run the conversion (check the annotation file names against your actual export):

```powershell
foreach ($split in @('train', 'valid', 'test')) {
    uv run --no-sync .\src\coco_to_masks.py --coco ".\dataset\$split\_annotations.coco.json" --images ".\dataset\$split" --out ".\dataset\$split\masks"
}
uv run --no-sync .\src\audit_dataset.py --dataset .\dataset --out .\results\dataset_audit.json
```

### Benchmarks with existing checkpoints (no training)

```powershell
.\benchmark_validation.ps1
.\optimizer_benchmark.ps1 -ValidateOnly
uv run --no-sync .\src\loss_benchmark.py --validate-only
```

These commands still require the dataset, checkpoints and working environment; full validation runs inference, but do not train. If PowerShell blocks a known trusted local script because it was downloaded, inspect it and unblock that specific file if permitted by your security policy. Do not change global execution policy to bypass restrictions.

### Training commands (when GPU access is available)

```powershell
.\train_new_models.ps1
.\optimizer_benchmark.ps1
uv run --no-sync .\src\loss_benchmark.py
```

These produce or reuse checkpoints as supported by each benchmark. Keep pre-existing experiment directories and inspect incomplete runs rather than deleting them. To start a new single model, use a unique `--out` directory. Run `train.py --help` for configuration flags.

### Prediction and evaluation

```powershell
uv run --no-sync .\src\predict.py --checkpoint .\runs\resnet18_loss_bce\best_model.pt --images .\dataset\valid --out .\results\bce_predictions --threshold 0.5
uv run --no-sync .\src\validate.py --checkpoint .\runs\resnet18_loss_bce\best_model.pt --images .\dataset\valid --masks .\dataset\valid\masks --out .\results\validation_bce --split valid --threshold 0.5 --samples 5
```

For example visualizations, `validate.py` exports `random_examples.png` and `worst_examples.png`. Review redistribution permission, attribution and privacy before adding real scans to a public repository. Include both representative successes and failures, not only favorable predictions.

### Next experiments

Once compute is available, first re-evaluate the best learning-rate/dropout checkpoints at the same original resolution before comparing them. Then compare a small shortlist of candidates under matched seeds (e.g. 42, 123, 2027). For the loss shortlist, the following is a proposed experiment, not completed results:

```powershell
uv run --no-sync .\src\robustness_benchmark.py --runs resnet18_loss_bce resnet18_opt_adamax resnet18_loss_focal_tversky --seeds 42 123 2027
```

Report mean and variation, including small-area results, zero-overlap failures and recall. Seed variation is not a patient-level confidence interval. Freeze the final configuration and threshold before additional test evaluation. The existing test subset was used previously for exploratory comparisons; report that limitation, and obtain a genuinely independent patient-separated dataset with precise expert contours for stronger evidence.

## References

Architecture and optimization papers motivating the implementations (not external benchmark results):

- Ronneberger, Fischer & Brox (2015), [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597).
- Zhou et al. (2018), [UNet++: A Nested U-Net Architecture for Medical Image Segmentation](https://arxiv.org/abs/1807.10165).
- Oktay et al. (2018), [Attention U-Net: Learning Where to Look for the Pancreas](https://arxiv.org/abs/1804.03999).
- Chen et al. (2021), [TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation](https://arxiv.org/abs/2102.04306).
- Kingma & Ba (2014/2015), [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980).
- Loshchilov & Hutter (2017/2019), [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101).
- Lin et al. (2017), [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002).
- Salehi, Erdogmus & Gholipour (2017), [Tversky loss function for image segmentation using 3D fully convolutional deep networks](https://arxiv.org/abs/1706.05721).
- Abraham & Khan (2018/2019), [A Novel Focal Tversky loss function with improved Attention U-Net for lesion segmentation](https://arxiv.org/abs/1810.07842).

For numerical results, the primary evidence is the project's own [benchmark CSV files](../benchmarks/) and the [results provenance](RESULTS.md#result-provenance), not the publications above.
