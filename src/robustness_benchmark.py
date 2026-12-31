"""Repeat selected configurations on matched seeds and summarize variability."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from math import isfinite

from experiment_runner import (
    ROOT, DATA_KEYS, valid_name, read_config, require_complete,
    ensure_run, evaluate_run, same_validation,
)

METRICS = (
    "dice_mean", "iou_mean", "recall_positive_mean",
    "precision_mean_defined", "missed_positive_images", "small_area_dice", "small_area_recall",
)


def summarize(rows, seeds):
    """Compute sample standard deviations across seeds, not across patients."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["candidate"]].append(row)
    result = []
    for name, items in groups.items():
        actual_seeds = [row["seed"] for row in items]
        if sorted(actual_seeds) != sorted(seeds):
            raise ValueError(f"Incomplete or duplicated seeds for {name}.")
        item = {"candidate": name, "n_seeds": len(items)}
        for key in METRICS:
            vals = [float(r[key]) for r in items if r.get(key) is not None]
            if not all(isfinite(v) for v in vals):
                raise ValueError(f"Non-finite metric for {name}: {key}")
            item[f"{key}_mean"] = mean(vals) if vals else None
            item[f"{key}_std"] = stdev(vals) if len(vals) > 1 else None
            item[f"{key}_n"] = len(vals)
        result.append(item)
    return sorted(result, key=lambda x: x["dice_mean_mean"], reverse=True)


def write_reports(rows, summary, out):
    out.mkdir(parents=True, exist_ok=True)
    for path, data in ((out/"seed_metrics.csv", rows), (out/"robustness_summary.csv", summary)):
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, max(3.5, len(summary)*.75 + 1)))
    y = list(range(len(summary)))
    means = [r["dice_mean_mean"] for r in summary]
    stds = [r["dice_mean_std"] or 0 for r in summary]
    ax.barh(y, means, xerr=stds, capsize=4, color="#287d77")
    ax.set_yticks(y, [r["candidate"] for r in summary])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Mean validation Dice")
    ax.set_title("Across-seed mean ± sample standard deviation")
    for pos, avg, sd in zip(y, means, stds):
        ax.text(min(avg+sd+.012, .95), pos, f"{avg:.3f} ± {sd:.3f}",
                va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out/"robustness.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True,
                        help="Completed seed-42 candidate run names")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2027])
    parser.add_argument("--out", type=Path, default=Path("results/robustness"))
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if len(set(args.runs)) != len(args.runs) or len(args.runs) < 2:
        parser.error("Provide at least two distinct candidates.")
    if (len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2 or
        42 not in args.seeds or any(seed < 0 or seed >= 2**32-10000 for seed in args.seeds)):
        parser.error("Provide distinct valid seeds including 42.")
    references = []
    for name in args.runs:
        run = ROOT/"runs"/valid_name(name)
        cfg = read_config(run)
        require_complete(run, cfg)
        if cfg["seed"] != 42:
            parser.error(f"Reference candidate {name} must use seed 42.")
        references.append((run, cfg))
    for run, cfg in references[1:]:
        if any(Path(cfg[key]).resolve() != Path(references[0][1][key]).resolve() for key in DATA_KEYS):
            parser.error("All candidates must use the same dataset directories.")
    out = ROOT/args.out
    rows, reports = [], []
    for original, base in references:
        candidate = base["run_name"]
        for seed in args.seeds:
            if seed == 42:
                run, cfg = original, base
            else:
                expected = {**base, "seed": seed, "run_name": f"robust_{candidate}_s{seed}"}
                run = ensure_run(expected, train=not args.validate_only)
                cfg = read_config(run)
            path = evaluate_run(run, cfg, out/candidate/f"seed_{seed}")
            report = json.loads(path.read_text(encoding="utf-8"))
            reports.append(report)
            small = report.get("annotation_area_bands", {}).get("up_to_1_percent", {})
            report["small_area_dice"] = small.get("dice_mean")
            report["small_area_recall"] = small.get("recall_mean")
            rows.append({
                "candidate": candidate, "seed": seed, "run_name": cfg["run_name"],
                "optimizer": cfg["optimizer"], "loss": cfg["loss"], "lr": cfg["lr"],
                **{key: report.get(key) for key in METRICS},
            })
    same_validation(reports)
    summary = summarize(rows, args.seeds)
    write_reports(rows, summary, out)
    for row in summary:
        print(f"{row['candidate']}: Dice={row['dice_mean_mean']:.4f} "
              f"± {row['dice_mean_std']:.4f} over {row['n_seeds']} seeds")
    print(f"Robustness reports: {out}")


if __name__ == "__main__":
    main()
