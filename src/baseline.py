"""
baseline.py

Non-learning segmentation baseline: apply Otsu thresholding to each
grayscale image and use it as a reference for learned models (U-Net).

Usage:
    python baseline.py --images path/to/images_dir --out path/to/predictions_dir

Output:
    out/<file_name_without_extension>.png  (uint8 mask, 0 = background, 255 = tumor)

Note: Otsu thresholding separates bright and dark pixels throughout the image.
In brain MRI, the skull and healthy tissue may be similarly bright, so this
baseline can over-segment. It is a simple reference, not a diagnostic method.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from common import write_json
from skimage.filters import threshold_otsu
from skimage.morphology import binary_opening, binary_closing, disk

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def load_grayscale(image_path: Path) -> np.ndarray:
    img = Image.open(image_path).convert("L")
    return np.array(img, dtype=np.uint8)


def otsu_mask(gray: np.ndarray) -> np.ndarray:
    """Otsu thresholding with light morphological cleanup."""
    threshold = threshold_otsu(gray)
    binary = gray > threshold

    # Remove small isolated regions and close small holes.
    binary = binary_opening(binary, footprint=disk(2))
    binary = binary_closing(binary, footprint=disk(2))

    return (binary * 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True,
                         help="Directory containing input images")
    parser.add_argument("--out", type=Path, required=True,
                         help="Output directory for predicted masks")
    parser.add_argument("--run-name", default="otsu")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        p for p in args.images.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not image_paths or len({p.stem for p in image_paths}) != len(image_paths):
        raise ValueError("No images found or ambiguous file names.")
    expected = {p.stem + ".png" for p in image_paths}
    if {p.name for p in args.out.glob("*.png")} - expected:
        raise ValueError("Output directory contains unexpected masks from an earlier run.")
    for image_path in image_paths:
        gray = load_grayscale(image_path)
        mask = otsu_mask(gray)
        out_name = image_path.stem + ".png"
        Image.fromarray(mask).save(args.out / out_name)

    write_json(args.out / "prediction_metadata.json", {"model_name":"otsu", "run_name":args.run_name, "n_images":len(image_paths)})
    print(f"Model: Otsu | Run: {args.run_name} | Masks: {len(image_paths)}")


if __name__ == "__main__":
    main()