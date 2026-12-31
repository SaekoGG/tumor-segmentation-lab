"""
coco_to_masks.py

Convert COCO polygon segmentation annotations from a Roboflow export
into binary PNG masks, one per image.

Usage:
    python coco_to_masks.py --coco path/to/_annotations.coco.json \
                             --images path/to/images_dir \
                             --out path/to/masks_dir

Output:
    out/<file_name_without_extension>.png  (uint8 mask, 0 = background, 255 = tumor)

Note: if the dataset polygons are rectangles (bounding boxes), the resulting
masks represent box-based localization rather than anatomical contours.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def load_coco(coco_path: Path) -> dict:
    with open(coco_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_annotations_by_image(coco: dict) -> dict[int, list[dict]]:
    """Group annotations by image_id."""
    by_image: dict[int, list[dict]] = {}
    for ann in coco["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)
    return by_image


def polygons_from_segmentation(segmentation) -> list[list[tuple[float, float]]]:
    """
    Convert the COCO segmentation field from flat coordinate lists
    [x1,y1,x2,y2,...] into polygons [(x1,y1),(x2,y2),...].
    RLE annotations are not supported and raise an error.
    """
    polygons = []
    if isinstance(segmentation, dict):
        raise ValueError("RLE annotations are unsupported; conversion stopped.")
    if isinstance(segmentation, list):
        for poly in segmentation:
            if len(poly) < 6 or len(poly) % 2:
                raise ValueError("Invalid COCO polygon.")
            points = [(poly[i], poly[i + 1]) for i in range(0, len(poly), 2)]
            polygons.append(points)
    return polygons


def build_mask(width: int, height: int, annotations: list[dict]) -> np.ndarray:
    """Rasterize all annotations for an image into one binary mask."""
    mask_img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask_img)
    for ann in annotations:
        for polygon in polygons_from_segmentation(ann.get("segmentation", [])):
            if len(polygon) >= 3:
                draw.polygon(polygon, fill=255)
    return np.array(mask_img, dtype=np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco", type=Path, required=True,
                         help="Path to _annotations.coco.json")
    parser.add_argument("--images", type=Path, required=True,
                         help="Directory containing images (for correspondence checks)")
    parser.add_argument("--out", type=Path, required=True,
                         help="Output directory for PNG masks")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    coco = load_coco(args.coco)
    by_image = build_annotations_by_image(coco)

    n_written = 0
    n_missing_image = 0
    n_no_annotation = 0

    for image_info in coco["images"]:
        image_id = image_info["id"]
        file_name = image_info["file_name"]
        width = image_info["width"]
        height = image_info["height"]

        image_path = args.images / file_name
        if not image_path.exists():
            n_missing_image += 1
            raise FileNotFoundError(image_path)

        annotations = by_image.get(image_id, [])
        if not annotations:
            n_no_annotation += 1

        mask = build_mask(width, height, annotations)

        out_name = Path(file_name).stem + ".png"
        Image.fromarray(mask).save(args.out / out_name)
        n_written += 1

    print(f"Masks written       : {n_written}")
    print(f"Unannotated images  : {n_no_annotation}")
    print(f"Missing images      : {n_missing_image} (check --images if greater than zero)")


if __name__ == "__main__":
    main()