"""Strict evaluation of matching images: Dice, IoU, recall, and precision."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from common import scores, load_binary_mask, mask_fingerprint, write_json

def iou_score(pred, gt):
    return scores(pred,gt)["iou"]

def dice_score(pred, gt):
    return scores(pred,gt)["dice"]

def evaluate(pred_dir, gt_dir, model_name=None, run_name=None, csv_path=None, summary_path=None, split="unspecified"):
    pred_dir,gt_dir=Path(pred_dir),Path(gt_dir)
    pred={p.name:p for p in pred_dir.glob("*.png")}
    gt={p.name:p for p in gt_dir.glob("*.png")}
    if not gt or pred.keys()!=gt.keys():
        raise ValueError(f"Comparison rejected: {len(gt)} annotations, {len(pred)} predictions ; {len(gt.keys()-pred.keys())} missing, {len(pred.keys()-gt.keys())} unexpected.")
    meta_file=pred_dir/"prediction_metadata.json"
    meta=json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
    if model_name and meta.get("model_name") and model_name!=meta["model_name"]:
        raise ValueError("--model does not match prediction metadata.")
    model_name=model_name or meta.get("model_name")
    if not model_name:
        raise ValueError("Specify --model for predictions without metadata (e.g. otsu).")
    if run_name and meta.get("run_name") and run_name!=meta["run_name"]:
        raise ValueError("--run-name does not match prediction metadata.")
    run_name=run_name or meta.get("run_name") or pred_dir.name
    results=[{"file_name":name,**scores(load_binary_mask(pred[name]),load_binary_mask(gt[name]))} for name in sorted(gt)]
    positive=[r for r in results if r["gt_pixels"]>0]
    negative=[r for r in results if r["gt_pixels"]==0]
    def average(rows,key):
        vals=[r[key] for r in rows if r[key] is not None]
        return float(np.mean(vals)) if vals else None
    summary={**meta,"model_name":model_name,"run_name":run_name,"split":split,"images":len(results),
             "gt_fingerprint":mask_fingerprint(list(gt.values())),
             "positive_images":len(positive),"negative_images":len(negative),
             "dice_mean":average(results,"dice"),"dice_median":float(np.median([r["dice"] for r in results])),
             "iou_mean":average(results,"iou"),"iou_median":float(np.median([r["iou"] for r in results])),
             "dice_positive_mean":average(positive,"dice"),"iou_positive_mean":average(positive,"iou"),
             "precision_mean_defined":average(results,"precision"),"recall_positive_mean":average(positive,"recall"),
             "empty_gt_false_positive_images":sum(r["pred_pixels"]>0 for r in negative)}
    # Report localization failures separately from empty predictions.
    missed = sum(r["tp"] == 0 for r in positive)
    summary["missed_positive_images"] = missed
    summary["missed_positive_rate"] = missed / len(positive) if positive else None
    summary["empty_predictions_on_positive"] = sum(r["pred_pixels"] == 0 for r in positive)
    # Fixed, descriptive bins of annotated area as a fraction of image area.
    # These are not clinical tumor-size categories.
    bands = {
        "up_to_1_percent": [],
        "over_1_to_5_percent": [],
        "over_5_percent": [],
    }
    for row in positive:
        pixels = row["tp"] + row["fp"] + row["fn"] + row["tn"]
        fraction = row["gt_pixels"] / pixels
        name = ("up_to_1_percent" if fraction <= .01 else
                "over_1_to_5_percent" if fraction <= .05 else "over_5_percent")
        bands[name].append(row)
    summary["annotation_area_bands"] = {
        name: {
            "images": len(rows),
            "dice_mean": average(rows, "dice"),
            "recall_mean": average(rows, "recall"),
            "zero_overlap_images": sum(row["tp"] == 0 for row in rows),
        }
        for name, rows in bands.items()
    }
    print(f"EVALUATION | model: {model_name} | run: {run_name} | split : {split}")
    print(f"Images : {len(results)} ({len(positive)} non-empty annotations, {len(negative)} empty)")
    for k in ("dice_mean","dice_median","iou_mean","iou_median","dice_positive_mean","recall_positive_mean","precision_mean_defined"):
        v=summary[k]
        print(f"{k:26s}: {'n/a' if v is None else f'{v:.4f}'}")
    print(f"Empty annotations with false positives : {summary['empty_gt_false_positive_images']}/{len(negative)}")
    print(f"Positive images with zero overlap: {missed}/{len(positive)}")
    print(f"Empty predictions on positive images: {summary['empty_predictions_on_positive']}/{len(positive)}")
    for band, report in summary["annotation_area_bands"].items():
        if report["images"]:
            print(f"Area band {band}: n={report['images']}, Dice={report['dice_mean']:.4f}, "
                  f"recall={report['recall_mean']:.4f}, no overlap={report['zero_overlap_images']}")
    if csv_path:
        csv_path=Path(csv_path)
        csv_path.parent.mkdir(parents=True,exist_ok=True)
        with csv_path.open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=["model_name","run_name",*results[0].keys()])
            writer.writeheader()
            writer.writerows({"model_name":model_name,"run_name":run_name,**r} for r in results)
        summary_path=summary_path or csv_path.with_suffix(".json")
    if summary_path:
        summary_path=Path(summary_path)
        summary_path.parent.mkdir(parents=True,exist_ok=True)
        write_json(summary_path,summary)
    return summary,results

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions",type=Path,required=True)
    p.add_argument("--ground-truth",type=Path,required=True)
    p.add_argument("--model")
    p.add_argument("--run-name")
    p.add_argument("--split",choices=("train","valid","test"),default="unspecified")
    p.add_argument("--csv",type=Path)
    p.add_argument("--summary",type=Path)
    a=p.parse_args()
    evaluate(a.predictions,a.ground_truth,a.model,a.run_name,a.csv,a.summary,a.split)

if __name__=="__main__":
    main()
