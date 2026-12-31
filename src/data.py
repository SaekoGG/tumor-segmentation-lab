"""Grayscale inputs and synchronized geometric transformations."""
from pathlib import Path
import random
import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
RESAMPLE = Image.Resampling


def image_paths(folder):
    paths = sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise ValueError(f"No images found in {folder}")
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError(f"Ambiguous file names in {folder}")
    return paths


def pairs(images, masks):
    paths = image_paths(images)
    masks = Path(masks)
    expected = {p.stem + ".png" for p in paths}
    found = {p.name for p in masks.glob("*.png")}
    if expected != found:
        raise ValueError(f"Image/mask pairing mismatch: {len(expected-found)} missing, {len(found-expected)} unexpected")
    return [(p, masks / (p.stem + ".png")) for p in paths]


def read_gray(path):
    with Image.open(path) as im:
        return im.convert("L")


def array01(image):
    return np.asarray(image, dtype=np.float32) / 255.0


def training_stats(image_dir, size):
    total = sum_x = sum_x2 = 0.0
    for p in tqdm(image_paths(image_dir), desc="Training statistics", unit="img"):
        x = array01(read_gray(p).resize((size, size), RESAMPLE.BILINEAR)).astype(np.float64)
        total += x.size
        sum_x += x.sum()
        sum_x2 += np.square(x).sum()
    mean = sum_x / total
    std = max((max(0., sum_x2 / total - mean**2))**0.5, 1e-6)
    return {"mode": "standard", "mean": float(mean), "std": float(std)}


def image_tensor(im, size, norm):
    x = array01(im.resize((size, size), RESAMPLE.BILINEAR))
    return torch.from_numpy((x - norm["mean"]) / norm["std"]).unsqueeze(0)


class SegmentationDataset(Dataset):
    def __init__(self, images, masks, size, norm, augment=False, flip=False):
        self.pairs = pairs(images, masks)
        self.size = size
        self.norm = norm
        self.augment = augment
        self.flip = flip

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        ip, mp = self.pairs[idx]
        im, mask = read_gray(ip), read_gray(mp)
        if im.size != mask.size:
            raise ValueError(f"Image/mask size mismatch: {ip.name}, {im.size} / {mask.size}")
        size = (self.size, self.size)
        im = im.resize(size, RESAMPLE.BILINEAR)
        mask = mask.resize(size, RESAMPLE.NEAREST)
        if self.augment:
            angle = random.uniform(-12, 12)
            im = im.rotate(angle, resample=RESAMPLE.BILINEAR, fillcolor=0)
            mask = mask.rotate(angle, resample=RESAMPLE.NEAREST, fillcolor=0)
            if self.flip and random.random() < 0.5:
                im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            im = ImageEnhance.Brightness(im).enhance(random.uniform(0.90, 1.10))
            im = ImageEnhance.Contrast(im).enhance(random.uniform(0.90, 1.10))
        x = image_tensor(im, self.size, self.norm)
        y = torch.from_numpy((np.asarray(mask) > 127).astype(np.float32)).unsqueeze(0)
        return x, y
