"""Compare reports only when the dataset split and ground-truth masks match."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports",type=Path,nargs="+")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    reports=[json.loads(path.read_text(encoding="utf-8")) for path in a.reports]
    if len(reports)<2:
        p.error("Provide at least two reports.")
    if len({(r["split"],r["images"],r["gt_fingerprint"]) for r in reports})!=1:
        raise ValueError("Comparison rejected: dataset split or ground truth differs.")
    if len({r["run_name"] for r in reports})!=len(reports):
        raise ValueError("Each run must have a unique name.")
    if reports[0]["split"]=="unspecified":
        print("WARNING: unspecified split; verify mask provenance.")
    for report in reports:
        small = report.get("annotation_area_bands", {}).get("up_to_1_percent", {})
        report["small_area_dice"] = small.get("dice_mean")
        report["small_area_recall"] = small.get("recall_mean")
        report["small_area_missed_images"] = small.get("zero_overlap_images")
    reports.sort(key=lambda r:r["dice_mean"],reverse=True)
    fields=["run_name","model_name","split","images","dice_mean","iou_mean","dice_median","dice_positive_mean","recall_positive_mean","precision_mean_defined", "image_size", "pretrained", "epoch", "threshold", "missed_positive_images", "missed_positive_rate", "empty_predictions_on_positive", "optimizer", "weight_decay", "lr", "seed", "batch_size", "loss", "focal_alpha", "focal_gamma", "tversky_alpha", "tversky_beta", "focal_tversky_exponent", "small_area_dice", "small_area_recall", "small_area_missed_images"]
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/"comparison.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
        w.writeheader()
        w.writerows(reports)
    print(f"{'Run':28} {'Dice':>8} {'IoU':>8}")
    for r in reports:
        print(f"{r['run_name'][:28]:28} {r['dice_mean']:8.4f} {r['iou_mean']:8.4f}")
    fig,ax=plt.subplots(figsize=(10,max(3,len(reports)*.65+1)))
    y=list(range(len(reports)))
    ax.barh([i-.16 for i in y],[r["dice_mean"] for r in reports],height=.3,label="Dice",color="#21867f")
    ax.barh([i+.16 for i in y],[r["iou_mean"] for r in reports],height=.3,label="IoU",color="#6c92c0")
    ax.set_yticks(y,[r["run_name"] for r in reports])
    ax.invert_yaxis()
    ax.set_xlim(0,1.08)
    for i,r in enumerate(reports):
        for offset,k in ((-.16,"dice_mean"),(.16,"iou_mean")):
            ax.text(r[k]+.012,i+offset,f"{r[k]:.3f}",va="center",fontsize=9)
    ax.set_title(f"Comparison — {reports[0]['split']} ({reports[0]['images']} images)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(a.out/"comparison.png",dpi=150)
    plt.close(fig)

if __name__=="__main__":
    main()
