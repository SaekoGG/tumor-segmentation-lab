"""Predict masks at original resolution and record run metadata."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from tqdm import tqdm
from data import image_paths, read_gray, image_tensor, RESAMPLE
from checkpoint import load_checkpoint, restore_model, metadata
from common import write_json

@torch.inference_mode()
def predict_one(model, image, size, norm, device, threshold=.5):
    x=image_tensor(image,size,norm).unsqueeze(0).to(device)
    pred=(model(x).float().sigmoid()[0,0]>threshold).cpu().numpy()
    return np.asarray(Image.fromarray(pred.astype(np.uint8)*255).resize(image.size,RESAMPLE.NEAREST))

def predict_folder(checkpoint, images, out, threshold=.5, device=None):
    if not 0 < threshold < 1:
        raise ValueError("Threshold must be strictly between 0 and 1.")
    device=device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt=load_checkpoint(checkpoint,device)
    model=restore_model(ckpt,device)
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    paths=image_paths(images)
    expected={p.stem+".png" for p in paths}
    unexpected={p.name for p in out.glob("*.png")}-expected
    if unexpected:
        raise ValueError(f"Prediction directory contains {len(unexpected)} unexpected masks from an earlier run.")
    print(f"Model: {ckpt['model_name']} | Run: {ckpt['run_name']} | Epoch: {ckpt['epoch']} | Device : {device}")
    print(f"Image size: {ckpt['image_size']} | Threshold: {threshold} | Images : {len(paths)}")
    for p in tqdm(paths,desc="Prediction",unit="img"):
        mask=predict_one(model,read_gray(p),ckpt["image_size"],ckpt["normalization"],device,threshold)
        Image.fromarray(mask).save(out/(p.stem+".png"))
    write_json(out/"prediction_metadata.json",{**metadata(ckpt),"threshold":threshold,"checkpoint_name":Path(checkpoint).name,"n_images":len(paths)})
    return ckpt

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--images",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threshold",type=float,default=.5)
    a=p.parse_args()
    predict_folder(a.checkpoint,a.images,a.out,a.threshold)

if __name__=="__main__":
    main()
