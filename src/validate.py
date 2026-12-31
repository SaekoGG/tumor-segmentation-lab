"""Predict and evaluate at original resolution; save random and worst-case grids."""
import argparse
from pathlib import Path
import numpy as np
from data import pairs, read_gray
from predict import predict_folder
from evaluate import evaluate
from common import load_binary_mask
from preview import render_grid, sample_indices

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--images",type=Path,required=True)
    p.add_argument("--masks",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--split",choices=("valid","test"),default="valid")
    p.add_argument("--samples",type=int,default=4)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--threshold",type=float,default=.5)
    p.add_argument("--show",action="store_true",help="Open preview grids in a Matplotlib window")
    a=p.parse_args()
    if a.samples<1:
        p.error("--samples must be >= 1")
    entries=pairs(a.images,a.masks)
    pred_dir=a.out/"predictions"
    predict_folder(a.checkpoint,a.images,pred_dir,a.threshold)
    summary,res=evaluate(pred_dir,a.masks,csv_path=a.out/"metrics.csv",split=a.split)
    scores={r["file_name"]:r["dice"] for r in res}
    def items(indices):
        return [(entries[i][0].name,np.asarray(read_gray(entries[i][0])),
                load_binary_mask(entries[i][1]),load_binary_mask(pred_dir/entries[i][1].name)) for i in indices]
    random_ids=sample_indices(len(entries),a.samples,a.seed)
    worst_ids=sorted(range(len(entries)),key=lambda i:scores[entries[i][1].name])[:a.samples]
    title=f"{summary['run_name']} | {a.split} | epoch {summary['epoch']}"
    render_grid(items(random_ids),a.out/"random_examples.png",title+" — random examples",a.show)
    render_grid(items(worst_ids),a.out/"worst_examples.png",title+" — lowest Dice scores",a.show)
    print(f"Results and visualizations: {a.out}")

if __name__=="__main__":
    main()
