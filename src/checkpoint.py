from pathlib import Path
import torch
from model import create_model
from losses import normalize_loss_config, LOSS_DEFAULTS

def load_checkpoint(path, device):
    # Legacy checkpoints: keep supporting the original keys.
    ckpt = torch.load(path, map_location=device, weights_only=True)
    ckpt.setdefault("model_name", "unet-lite")
    ckpt.setdefault("run_name", Path(path).parent.name)
    ckpt.setdefault("dropout", 0.0)
    ckpt.setdefault("normalization", {"mode": "unit", "mean": 0.0, "std": 1.0})
    ckpt.setdefault("pretrained", False)
    # The original project used Adam with no weight decay.
    ckpt.setdefault("optimizer", "adam")
    ckpt.setdefault("weight_decay", 0.0)
    return normalize_loss_config(ckpt)

def restore_model(ckpt, device):
    model = create_model(ckpt["model_name"], dropout=ckpt["dropout"],
                         base_channels=ckpt.get("base_channels"), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval()

def metadata(ckpt):
    keys = ("model_name", "run_name", "epoch", "image_size", "base_channels", "dropout",
            "normalization", "pretrained", "seed", "val_dice", "val_iou", "augment", "flip",
            "optimizer", "weight_decay", "lr", "batch_size")
    return {k: ckpt[k] for k in (*keys, *LOSS_DEFAULTS) if k in ckpt}

def atomic_save(obj, path):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)
