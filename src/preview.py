"""Visual comparison grids and contours without modifying source data."""
from pathlib import Path
import random
import numpy as np
from PIL import Image
import matplotlib
import matplotlib.pyplot as plt
from common import scores, load_binary_mask

def sample_indices(n, count, seed):
    return sorted(random.Random(seed).sample(range(n), min(n, count)))

def render_grid(items, path, title, show=False):
    # Items: (name, grayscale image, boolean ground truth, boolean prediction).
    if not items:
        return
    fig, axes = plt.subplots(len(items), 4, squeeze=False, figsize=(12, 2.85*len(items)))
    for i, (name, image, gt, pred) in enumerate(items):
        m = scores(pred, gt)
        for ax, arr, label in zip(axes[i], (image, gt, pred, image),
                                    (name[:38], "Annotation", "Prediction", f"Dice {m['dice']:.3f} | IoU {m['iou']:.3f}")):
            ax.imshow(arr, cmap="gray", vmin=0, vmax=1 if arr.dtype == bool else 255)
            ax.set_title(label, fontsize=9)
            ax.axis("off")
        # Draw contours only for non-empty, non-full masks.
        if gt.any() and not gt.all():
            axes[i,3].contour(gt.astype(float), levels=[.5], colors=["#35d396"], linewidths=1.5)
        if pred.any() and not pred.all():
            axes[i,3].contour(pred.astype(float), levels=[.5], colors=["#ff7373"], linewidths=1.5)
        axes[i,3].set_xlabel("Green: annotation | red: prediction")
    fig.suptitle(title + "\nGreen: annotation | red: prediction", fontsize=13)
    fig.tight_layout(rect=(0,0,1,.95))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    if show:
        plt.show()
    plt.close(fig)
