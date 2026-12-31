"""Shared orchestration for reproducible, non-destructive validation experiments."""

from pathlib import Path
import csv
import json
import re
import subprocess
import sys
from math import isfinite

from optimizers import normalize_legacy_config
from losses import LOSS_DEFAULTS, normalize_loss_config, validate_loss_settings

ROOT = Path(__file__).resolve().parents[1]
DATA_KEYS = ("train_images", "train_masks", "val_images", "val_masks")
PROTOCOL_KEYS = (
    "model_name", "run_name", "image_size", "base_channels", "dropout",
    "pretrained", "seed", "augment", "flip", "lr", "batch_size",
    "normalization_mode", "patience", "amp", "optimizer", "weight_decay",
    "epochs_requested", *DATA_KEYS, *LOSS_DEFAULTS,
)


def valid_name(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError(f"Invalid run name: {name}")
    return name


def read_config(run):
    path = Path(run) / "config.json"
    cfg = normalize_loss_config(normalize_legacy_config(
        json.loads(path.read_text(encoding="utf-8-sig"))
    ))
    missing = set(PROTOCOL_KEYS) - cfg.keys()
    if missing:
        raise ValueError(f"Incomplete configuration in {path}: {sorted(missing)}")
    validate_loss_settings({key: cfg[key] for key in LOSS_DEFAULTS})
    for key in DATA_KEYS:
        if not Path(cfg[key]).is_dir():
            raise FileNotFoundError(f"Saved dataset directory is unavailable: {cfg[key]}")
    return cfg


def assert_protocol(actual, expected):
    differences = []
    for key in PROTOCOL_KEYS:
        a, b = actual[key], expected[key]
        if key in DATA_KEYS:
            a, b = Path(a).resolve(), Path(b).resolve()
        if a != b:
            differences.append(key)
    if differences:
        raise ValueError(f"Run settings differ: {', '.join(differences)}")
    if actual.get("normalization") != expected.get("normalization"):
        raise ValueError("Training-set normalization statistics differ.")
    if actual.get("torch_version") != expected.get("torch_version"):
        print("WARNING: PyTorch version differs from the reference run.", flush=True)


def history_state(run, cfg):
    """Return completion and the first best epoch using the training stop rule."""
    path = Path(run) / "history.csv"
    if not path.is_file() or not (Path(run) / "best_model.pt").is_file():
        return False, None
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        return False, None
    epochs = [int(row["epoch"]) for row in rows]
    values = [float(row["val_dice"]) for row in rows]
    if epochs != list(range(1, len(rows)+1)) or not all(isfinite(x) for x in values):
        raise ValueError(f"Invalid training history: {path}")
    best_epoch = 1 + max(range(len(values)), key=values.__getitem__)
    patience = cfg["patience"]
    completed = epochs[-1] >= cfg["epochs_requested"] or (
        patience > 0 and epochs[-1] - best_epoch >= patience
    )
    return completed, best_epoch


def require_complete(run, cfg):
    complete, best_epoch = history_state(run, cfg)
    if not complete:
        raise RuntimeError(f"Run is missing or incomplete: {run}")
    return best_epoch


def invoke(script, args):
    print(f"Running {script}: {' '.join(map(str, args))}", flush=True)
    subprocess.run([sys.executable, str(ROOT/"src"/script), *map(str, args)],
                   cwd=ROOT, check=True)


def training_args(cfg, out):
    args = []
    values = {
        "train-images": cfg["train_images"], "train-masks": cfg["train_masks"],
        "val-images": cfg["val_images"], "val-masks": cfg["val_masks"],
        "out": out, "run-name": cfg["run_name"], "model": cfg["model_name"],
        "epochs": cfg["epochs_requested"], "batch-size": cfg["batch_size"],
        "image-size": cfg["image_size"], "seed": cfg["seed"],
        "lr": cfg["lr"], "dropout": cfg["dropout"], "optimizer": cfg["optimizer"],
        "weight-decay": cfg["weight_decay"], "normalization": cfg["normalization_mode"],
        "patience": cfg["patience"], "workers": 0, "preview-every": 5,
        **{key.replace("_", "-"): cfg[key] for key in LOSS_DEFAULTS},
    }
    for flag, value in values.items():
        args.extend([f"--{flag}", str(value)])
    for flag, enabled in (
        ("--pretrained", cfg["pretrained"]), ("--no-augment", not cfg["augment"]),
        ("--flip", cfg["flip"]), ("--no-amp", not cfg["amp"]),
    ):
        if enabled:
            args.append(flag)
    return args


def ensure_run(expected, *, train):
    """Reuse a completed matching run or resume its intact checkpoint."""
    name = valid_name(expected["run_name"])
    run = ROOT/"runs"/name
    config_path = run/"config.json"
    if config_path.is_file():
        recorded = read_config(run)
        assert_protocol(recorded, expected)
        if history_state(run, recorded)[0]:
            print(f"Reusing completed run: {name}", flush=True)
            return run
    elif any((run/f).exists() for f in ("best_model.pt", "last_model.pt", "history.csv")):
        raise RuntimeError(f"Existing checkpoint has no saved configuration: {run}")
    if not train:
        raise RuntimeError(f"Run must finish before evaluation: {name}")
    import torch

    if expected["amp"] and not torch.cuda.is_available():
        raise RuntimeError("Reference used CUDA AMP, but CUDA is unavailable.")
    args = training_args(expected, run)
    if (run/"best_model.pt").is_file() and (run/"last_model.pt").is_file():
        args += ["--resume", str(run/"last_model.pt")]
    elif any((run/f).exists() for f in ("best_model.pt", "last_model.pt", "history.csv")):
        raise RuntimeError(f"Inconsistent checkpoints: {run}. Back up and inspect them.")
    invoke("train.py", args)
    recorded = read_config(run)
    assert_protocol(recorded, expected)
    require_complete(run, recorded)
    return run


def evaluate_run(run, cfg, out, *, threshold=0.5):
    best_epoch = require_complete(run, cfg)
    invoke("validate.py", [
        "--checkpoint", Path(run)/"best_model.pt",
        "--images", cfg["val_images"], "--masks", cfg["val_masks"],
        "--out", out, "--split", "valid", "--threshold", threshold,
        "--samples", 5, "--seed", 42,
    ])
    report = Path(out)/"metrics.json"
    data = json.loads(report.read_text(encoding="utf-8"))
    if (data["split"] != "valid" or data["run_name"] != cfg["run_name"] or
        data["epoch"] != best_epoch or data.get("seed") != cfg["seed"] or
        data.get("loss") != cfg["loss"] or data.get("optimizer") != cfg["optimizer"] or
        data.get("threshold") != threshold):
        raise ValueError(f"Report metadata does not match the requested run: {report}")
    return report


def same_validation(reports):
    keys = {(r["split"], r["images"], r["gt_fingerprint"]) for r in reports}
    if len(keys) != 1 or next(iter(keys))[0] != "valid":
        raise ValueError("Reports must use the same validation split and ground truth.")
