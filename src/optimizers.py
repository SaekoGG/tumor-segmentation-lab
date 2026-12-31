"""Optimizer registry for controlled comparisons of Adam and its variants."""

from math import isfinite

OPTIMIZER_NAMES = ("adam", "adamw", "amsgrad", "radam", "nadam", "adamax")


def create_optimizer(name, parameters, *, lr=1e-3, weight_decay=0.0):
    """Create an optimizer using an explicit LR and weight decay.

    A zero weight decay preserves the historical Adam training behavior.
    All other algorithm-specific options use PyTorch defaults.
    """
    if not isfinite(lr) or lr <= 0:
        raise ValueError("Learning rate must be finite and positive.")
    if not isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("Weight decay must be finite and non-negative.")
    import torch

    common = {"lr": lr, "weight_decay": weight_decay}
    if name == "adam":
        return torch.optim.Adam(parameters, **common)
    if name == "adamw":
        return torch.optim.AdamW(parameters, **common)
    if name == "amsgrad":
        return torch.optim.Adam(parameters, amsgrad=True, **common)
    if name == "radam":
        return torch.optim.RAdam(parameters, **common)
    if name == "nadam":
        return torch.optim.NAdam(parameters, **common)
    if name == "adamax":
        return torch.optim.Adamax(parameters, **common)
    raise ValueError(f"Unknown optimizer: {name}")


def normalize_legacy_config(config):
    """Add the optimizer settings omitted by the original project."""
    normalized = dict(config)
    normalized.setdefault("optimizer", "adam")
    normalized.setdefault("weight_decay", 0.0)
    return normalized
