"""Shared metrics and metadata helpers; evaluation does not require a GPU."""
import json
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image

def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def load_binary_mask(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("L")) > 127

def scores(pred, gt):
    p, g = np.asarray(pred, bool), np.asarray(gt, bool)
    if p.shape != g.shape:
        raise ValueError(f"Shape mismatch: {p.shape} / {g.shape}")
    tp = int(np.count_nonzero(p & g))
    fp = int(np.count_nonzero(p & ~g))
    fn = int(np.count_nonzero(~p & g))
    tn = p.size - tp - fp - fn
    return {"iou": tp/(tp+fp+fn) if tp+fp+fn else 1.,
            "dice": 2*tp/(2*tp+fp+fn) if tp+fp+fn else 1.,
            "precision": tp/(tp+fp) if tp+fp else None,
            "recall": tp/(tp+fn) if tp+fn else None,
            "specificity": tn/(tn+fp) if tn+fp else None,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "gt_pixels": tp+fn, "pred_pixels": tp+fp}

def mask_fingerprint(files):
    h = hashlib.sha256()
    for p in sorted(files, key=lambda x:x.name):
        h.update(p.name.encode("utf-8") + b"\0")
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()
