"""Binary segmentation objectives with explicit, checkpointed settings."""

from math import isclose, isfinite

LOSS_NAMES = ("bce-dice", "bce", "dice", "focal", "focal-dice",
              "tversky", "focal-tversky")
LOSS_DEFAULTS = {
    "loss": "bce-dice",
    "focal_alpha": 0.75,
    "focal_gamma": 2.0,
    "tversky_alpha": 0.3,
    "tversky_beta": 0.7,
    "focal_tversky_exponent": 0.75,
}
EPS = 1e-6


def normalize_loss_config(config):
    """Treat original project checkpoints as BCE + Dice runs."""
    result = dict(config)
    for key, value in LOSS_DEFAULTS.items():
        result.setdefault(key, value)
    return result


def validate_loss_settings(settings):
    """Validate the loss configuration, including weights/exponents."""
    if settings["loss"] not in LOSS_NAMES:
        raise ValueError(f"Unknown loss: {settings['loss']}")
    for key in LOSS_DEFAULTS:
        if key != "loss" and not isfinite(settings[key]):
            raise ValueError(f"Non-finite loss parameter: {key}")
    if not 0 < settings["focal_alpha"] < 1:
        raise ValueError("Focal alpha must be between 0 and 1.")
    if settings["focal_gamma"] < 0:
        raise ValueError("Focal gamma must be non-negative.")
    a, b = settings["tversky_alpha"], settings["tversky_beta"]
    if min(a, b) <= 0 or not isclose(a + b, 1.0, abs_tol=1e-8):
        raise ValueError("Tversky FP/FN weights must be positive and sum to 1.")
    if settings["focal_tversky_exponent"] <= 0:
        raise ValueError("Focal Tversky exponent must be positive.")


def bce_dice_loss(logits, masks):
    """Preserve the exact original unweighted BCE + soft Dice objective."""
    import torch.nn.functional as F

    logits = logits.float()
    probs = logits.sigmoid()
    inter = (probs * masks).sum((1, 2, 3))
    total = (probs + masks).sum((1, 2, 3))
    return F.binary_cross_entropy_with_logits(logits, masks) + (
        1 - ((2*inter + EPS) / (total + EPS)).mean()
    )


def create_loss(**overrides):
    """Return a callable taking raw logits and binary masks.

    Probability-space reductions are performed in float32 even with AMP.
    All overlap objectives average per image. BCE and focal average pixels.
    """
    import torch
    import torch.nn.functional as F

    settings = {**LOSS_DEFAULTS, **overrides}
    unknown = settings.keys() - LOSS_DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unknown loss settings: {sorted(unknown)}")
    validate_loss_settings(settings)
    name = settings["loss"]

    def criterion(logits, masks):
        if logits.shape != masks.shape or logits.ndim != 4:
            raise ValueError("Loss expects matching [N,C,H,W] tensors.")
        logits, masks = logits.float(), masks.float()
        if name == "bce-dice":
            return bce_dice_loss(logits, masks)
        if name == "bce":
            return F.binary_cross_entropy_with_logits(logits, masks)

        probs = logits.sigmoid()
        if name in ("dice", "focal-dice"):
            inter = (probs * masks).sum((1, 2, 3))
            total = (probs + masks).sum((1, 2, 3))
            dice = 1 - ((2*inter + EPS) / (total + EPS)).mean()
            if name == "dice":
                return dice

        if name in ("focal", "focal-dice"):
            bce = F.binary_cross_entropy_with_logits(logits, masks, reduction="none")
            # exp(-BCE) equals the probability assigned to the correct class.
            # -expm1(-BCE) is numerically stable near zero.
            one_minus_pt = -torch.expm1(-bce)
            alpha = settings["focal_alpha"]
            alpha_t = alpha*masks + (1-alpha)*(1-masks)
            gamma = settings["focal_gamma"]
            modulation = (torch.ones_like(one_minus_pt) if gamma == 0 else
                          one_minus_pt.clamp_min(EPS).pow(gamma))
            focal = (alpha_t * modulation * bce).mean()
            return focal if name == "focal" else focal + dice

        tp = (probs * masks).sum((1, 2, 3))
        fp = (probs * (1-masks)).sum((1, 2, 3))
        fn = ((1-probs) * masks).sum((1, 2, 3))
        score = (tp + EPS) / (
            tp + settings["tversky_alpha"]*fp + settings["tversky_beta"]*fn + EPS
        )
        error = (1-score).clamp(0, 1)
        if name == "tversky":
            return error.mean()

        exponent = settings["focal_tversky_exponent"]
        # Epsilon-shifted power has a finite gradient at an exact perfect match.
        return ((error + EPS).pow(exponent) - EPS**exponent).clamp_min(0).mean()

    return criterion
