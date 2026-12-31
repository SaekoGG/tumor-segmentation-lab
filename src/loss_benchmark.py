"""Compare loss functions while keeping the selected optimizer fixed."""

import argparse
from pathlib import Path
from experiment_runner import (ROOT, valid_name, read_config, require_complete,
                               ensure_run, evaluate_run, invoke)
from losses import LOSS_NAMES, LOSS_DEFAULTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="resnet18_opt_adamax",
                        help="Existing completed BCE + Dice run")
    parser.add_argument("--losses", choices=LOSS_NAMES[1:], nargs="+",
                        default=list(LOSS_NAMES[1:]))
    parser.add_argument("--prefix", default="resnet18_loss",
                        help="Prefix for the new experiment directory names")
    parser.add_argument("--out", type=Path, default=Path("results/loss_validation"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--train-only", action="store_true")
    modes.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if len(set(args.losses)) != len(args.losses):
        parser.error("Select each loss once.")
    baseline = ROOT/"runs"/valid_name(args.baseline)
    prefix = valid_name(args.prefix)
    base = read_config(baseline)
    require_complete(baseline, base)
    if base["loss"] != "bce-dice":
        parser.error("The reference run must use BCE + Dice.")
    if base["seed"] != 42:
        parser.error("Use a reference run with seed 42 for the initial ablation.")
    runs = [(baseline, base)]
    for loss in args.losses:
        expected = {**base, **LOSS_DEFAULTS, "loss": loss,
                    "run_name": f"{prefix}_{loss.replace('-', '_')}"}
        run = ensure_run(expected, train=not args.validate_only)
        runs.append((run, read_config(run)))
    if args.train_only:
        return
    out = ROOT/args.out
    reports = [
        evaluate_run(run, cfg, out/cfg["run_name"])
        for run, cfg in runs
    ]
    invoke("compare.py", [*reports, "--out", out/"benchmark"])
    print(f"Loss benchmark finished: {out/'benchmark'}")


if __name__ == "__main__":
    main()
