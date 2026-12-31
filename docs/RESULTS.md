# Experimental results

All three tables report mean per-image measurements at original annotation resolution on the same 429-image validation split, with probability threshold 0.50. Dice is the ordering metric. Small-area Dice is averaged over 32 annotated images with area up to 1% of image area. Zero-overlap means a positive image had no predicted pixel intersecting its annotation; it includes, but is not limited to, empty predictions.

## Architecture and resolution

![Architecture and resolution](figures/architectures.png)

| Configuration | Dice | IoU | Pixel recall | Zero-overlap images | Small-area Dice |
|---|---:|---:|---:|---:|---:|
| ResNet18 U-Net · pretrained (256) | **80.27%** | 70.44% | 83.82% | 11/429 | 71.33% |
| ResNet18 U-Net · scratch (256) | 79.15% | 68.93% | 82.43% | 10/429 | 68.30% |
| ResNet18 U-Net · pretrained (512) | 78.95% | 68.93% | 82.95% | 13/429 | 68.08% |
| U-Net++ (256) | 77.04% | 66.61% | 80.51% | 14/429 | 63.68% |
| Attention U-Net (256) | 76.82% | 66.59% | 80.83% | 19/429 | 67.92% |
| TransUNet-style (256) | 76.32% | 65.41% | 78.53% | 12/429 | 65.64% |
| U-Net Lite (256) | 75.92% | 65.65% | 76.43% | 21/429 | 67.52% |
| U-Net Wide (256) | 74.69% | 63.72% | 75.58% | 19/429 | 65.55% |
| U-Net Lite (512) | 72.08% | 60.97% | 75.86% | 20/429 | 61.56% |

[CSV data](../benchmarks/architectures.csv)

## Optimizer comparison

![Optimizer comparison](figures/optimizers.png)

| Configuration | Dice | IoU | Pixel recall | Zero-overlap images | Small-area Dice |
|---|---:|---:|---:|---:|---:|
| Adamax | **80.57%** | 70.70% | 82.95% | 10/429 | 68.04% |
| RAdam | 80.34% | 70.48% | 82.27% | 10/429 | 70.48% |
| Adam | 80.27% | 70.44% | 83.82% | 11/429 | 71.33% |
| AMSGrad | 80.15% | 70.32% | 82.70% | 10/429 | 68.73% |
| AdamW | 79.47% | 69.54% | 82.54% | 13/429 | 68.96% |
| NAdam | 79.45% | 69.61% | 82.00% | 11/429 | 69.42% |
| Adam + L2 | 78.51% | 68.11% | 82.13% | 9/429 | 70.16% |

[CSV data](../benchmarks/optimizers.csv)

## Loss-function comparison

![Loss-function comparison](figures/losses.png)

| Configuration | Dice | IoU | Pixel recall | Zero-overlap images | Small-area Dice |
|---|---:|---:|---:|---:|---:|
| BCE | **80.61%** | 70.80% | 83.09% | 10/429 | 67.85% |
| BCE + Dice | 80.57% | 70.70% | 82.95% | 10/429 | 68.04% |
| Focal Tversky | 80.27% | 70.18% | 86.91% | 8/429 | 64.45% |
| Dice | 80.07% | 70.22% | 82.46% | 10/429 | 67.66% |
| Tversky | 79.65% | 69.46% | 84.80% | 11/429 | 65.73% |
| Focal + Dice | 79.18% | 69.20% | 83.18% | 13/429 | 64.64% |
| Focal | 78.66% | 68.41% | 82.60% | 12/429 | 65.18% |

[CSV data](../benchmarks/losses.csv)

## Threshold sensitivity

![Threshold sensitivity](figures/thresholds.png)

[CSV data](../benchmarks/thresholds.csv). These are earlier ResNet18 checkpoints with Adam and BCE + Dice, not the later Adamax/BCE checkpoint. A larger threshold may trade off pixel recall against precision. Select the threshold on validation only; this study does not establish a final threshold for the new losses.

## Interpretation

- At 256 pixels, the pretrained ResNet18 U-Net is the best observed architecture configuration. Its 512-pixel run is lower; the batch size changed too, so the resolution effect is not isolated.
- Adamax has the highest observed Dice among the optimizer settings at one common learning rate. Adam has higher small-area Dice than Adamax (71.33% vs 68.04%).
- BCE with Adamax has a mean Dice of 0.8060983695 versus 0.8057427210 for BCE + Dice: a difference of 0.0356 percentage points. The difference is descriptive, not evidence of statistical superiority.
- Focal Tversky has higher mean positive pixel recall (86.91%) and fewer zero-overlap images (8/429) than BCE (83.09%; 10/429), while its mean Dice is slightly lower. Focal Tversky's recall for small-area annotations is 91.48%, but small-area Dice is 64.45%.
- The original-resolution comparison of the earlier learning-rate and dropout sweep is not included because comparable results were not supplied.
- Model selection and multiple comparisons use the same validation split. Robustness across seeds and independent patient-level evaluation remain pending.

## Result provenance

Architecture, optimizer and threshold CSVs are transcriptions of the project console evaluation logs supplied by the project owner on December 30, 2026; those logs report four decimal places. The loss CSV is the unmodified `comparison.csv` supplied on December 31, 2026. The original loss chart is retained [here](figures/losses_original.webp). The charts and tables were generated from the included CSVs, not from new training.
