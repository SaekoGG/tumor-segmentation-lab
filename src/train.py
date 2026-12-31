"""Train segmentation models with run history, validation, and named checkpoints."""
import argparse
from math import isfinite
import csv
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import SegmentationDataset, training_stats, read_gray, RESAMPLE
from model import create_model, MODEL_NAMES, BASE_CHANNELS
from optimizers import create_optimizer, OPTIMIZER_NAMES, normalize_legacy_config
from losses import (LOSS_NAMES, LOSS_DEFAULTS, create_loss, validate_loss_settings,
                    normalize_loss_config, bce_dice_loss as loss_fn)
from checkpoint import atomic_save, load_checkpoint
from preview import render_grid, sample_indices
from common import write_json

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def batch_scores(logits, masks):
    pred = logits.float().sigmoid() > .5
    gt = masks > .5
    inter = (pred & gt).sum((1,2,3)).float()
    union = (pred | gt).sum((1,2,3)).float()
    total = pred.sum((1,2,3)) + gt.sum((1,2,3))
    dice = torch.where(total == 0, 1., 2*inter/total)
    iou = torch.where(union == 0, 1., inter/union)
    return iou.sum().item(), dice.sum().item()

def run_epoch(model, loader, device, optimizer=None, scaler=None, amp=False,
              epoch=1, epochs=1, loss_function=loss_fn):
    training = optimizer is not None
    model.train(training)
    total = loss_sum = iou_sum = dice_sum = 0
    bar = tqdm(loader, desc=f"{epoch:03d}/{epochs:03d} {'Train' if training else 'Val  '}", unit="batch")
    with torch.set_grad_enabled(training):
        for x, y in bar:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = loss_function(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss: try --no-amp or a smaller learning rate.")
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            iou, dice = batch_scores(logits.detach(), y)
            n = x.size(0)
            total += n
            loss_sum += loss.item()*n
            iou_sum += iou
            dice_sum += dice
            bar.set_postfix(loss=f"{loss_sum/total:.4f}", dice=f"{dice_sum/total:.4f}", iou=f"{iou_sum/total:.4f}")
    return {"loss":loss_sum/total, "iou":iou_sum/total, "dice":dice_sum/total}

@torch.no_grad()
def preview_epoch(model, ds, device, ids, path, title):
    model.eval()
    items = []
    for i in ids:
        x, y = ds[i]
        ip, _ = ds.pairs[i]
        image = np.asarray(read_gray(ip).resize((ds.size, ds.size), RESAMPLE.BILINEAR))
        pred = (model(x.unsqueeze(0).to(device)).sigmoid()[0,0] > .5).cpu().numpy()
        items.append((ip.name, image, y[0].numpy() > .5, pred))
    render_grid(items, path, title)

def save_history(history, out):
    with (out/"history.csv").open("w", newline="", encoding="utf-8") as f:
        writer=csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    fig, axes=plt.subplots(1,2,figsize=(11,4))
    epochs=[r["epoch"] for r in history]
    for ax, metric in zip(axes, ("loss","dice")):
        for split in ("train","val"):
            ax.plot(epochs,[r[f"{split}_{metric}"] for r in history],label=split)
        ax.set(xlabel="Epoch",ylabel=metric, title=metric.capitalize())
        ax.legend()
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out/"history.png", dpi=150)
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("train-images","train-masks","val-images","val-masks","out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--model", choices=MODEL_NAMES, default="unet-lite")
    p.add_argument("--run-name")
    p.add_argument("--epochs", type=int, default=50, help="Total number of epochs (including after resuming)")
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--image-size",type=int,default=256)
    p.add_argument("--lr",type=float,default=1e-3)
    p.add_argument("--optimizer",choices=OPTIMIZER_NAMES,default="adam",
                   help="Optimizer algorithm (default: adam)")
    p.add_argument("--weight-decay",type=float,default=0.0,
                   help="Weight decay coefficient (explicit; default: 0)")
    p.add_argument("--loss", choices=LOSS_NAMES, default=LOSS_DEFAULTS["loss"],
                   help="Training objective (default: original BCE + Dice)")
    p.add_argument("--focal-alpha", type=float, default=LOSS_DEFAULTS["focal_alpha"],
                   help="Focal loss foreground coefficient")
    p.add_argument("--focal-gamma", type=float, default=LOSS_DEFAULTS["focal_gamma"],
                   help="Focal modulation exponent")
    p.add_argument("--tversky-alpha", type=float, default=LOSS_DEFAULTS["tversky_alpha"],
                   help="Tversky false-positive weight")
    p.add_argument("--tversky-beta", type=float, default=LOSS_DEFAULTS["tversky_beta"],
                   help="Tversky false-negative weight")
    p.add_argument("--focal-tversky-exponent", type=float,
                   default=LOSS_DEFAULTS["focal_tversky_exponent"],
                   help="Exponent applied to the Tversky error")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--workers",type=int,default=0,help="0 is recommended for the first run on Windows")
    p.add_argument("--dropout",type=float,default=.15)
    p.add_argument("--normalization",choices=("unit","standard"),default="standard")
    p.add_argument("--no-augment",action="store_true")
    p.add_argument("--flip",action="store_true",help="Use only if left-right mirroring is appropriate")
    p.add_argument("--pretrained",action="store_true",help="ImageNet weights, available only for unet-resnet18")
    p.add_argument("--no-amp",action="store_true")
    p.add_argument("--resume",type=Path,help="last_model.pt from an existing run")
    p.add_argument("--patience",type=int,default=10,help="Early stopping; 0 disables it")
    p.add_argument("--preview-every",type=int,default=1,help="0 disables previews")
    p.add_argument("--preview-count",type=int,default=4)
    a=p.parse_args()
    if a.epochs<1 or a.batch_size<1 or a.image_size<64 or a.image_size%32 or not 0<=a.dropout<1 or a.lr<=0 or min(a.workers,a.patience,a.preview_every,a.preview_count)<0:
        p.error("Invalid arguments: image size must be >=64 and divisible by 32, LR must be positive, dropout in [0,1), and counts must be valid.")
    if not isfinite(a.lr) or not isfinite(a.weight_decay) or a.weight_decay < 0:
        p.error("Learning rate must be finite; weight decay must be finite and non-negative.")
    if a.pretrained and a.model!="unet-resnet18":
        p.error("--pretrained is only available for unet-resnet18.")
    loss_settings = {key: getattr(a, key) for key in LOSS_DEFAULTS}
    try:
        validate_loss_settings(loss_settings)
    except ValueError as exc:
        p.error(str(exc))
    criterion = create_loss(**loss_settings)
    a.out.mkdir(parents=True,exist_ok=True)
    if not a.resume and any((a.out/f).exists() for f in ("best_model.pt","last_model.pt","history.csv")):
        p.error("Run directory already exists. Choose a new --out or provide --resume.")
    if a.resume and a.resume.resolve() != (a.out/"last_model.pt").resolve():
        p.error("--resume must point to last_model.pt inside --out.")
    seed_all(a.seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp=device.type=="cuda" and not a.no_amp
    torch.backends.cudnn.benchmark=False
    config=dict(model_name=a.model,run_name=a.run_name or a.out.name,image_size=a.image_size,
                base_channels=BASE_CHANNELS[a.model],
                dropout=a.dropout,pretrained=a.pretrained,seed=a.seed,augment=not a.no_augment,flip=a.flip,lr=a.lr,
                batch_size=a.batch_size,normalization_mode=a.normalization,patience=a.patience,amp=amp,
                optimizer=a.optimizer,weight_decay=a.weight_decay,
                train_images=str(a.train_images.resolve()),train_masks=str(a.train_masks.resolve()),
                val_images=str(a.val_images.resolve()),val_masks=str(a.val_masks.resolve()),
                **loss_settings)
    prior=load_checkpoint(a.resume,device) if a.resume else None
    if prior and (not isinstance(prior.get("config"), dict) or
                  normalize_loss_config(normalize_legacy_config(prior["config"])) != config):
        raise ValueError("Cannot resume: settings or paths differ from the original run.")
    if prior and not (a.out/"best_model.pt").is_file():
        raise ValueError("Cannot resume: best_model.pt is missing.")
    norm=prior["normalization"] if prior else training_stats(a.train_images,a.image_size) if a.normalization=="standard" else {"mode":"unit","mean":0.0,"std":1.0}
    train_ds=SegmentationDataset(a.train_images,a.train_masks,a.image_size,norm,not a.no_augment,a.flip)
    val_ds=SegmentationDataset(a.val_images,a.val_masks,a.image_size,norm)
    sample=sample_indices(len(val_ds),a.preview_count,a.seed)
    generator=torch.Generator()
    options=dict(batch_size=a.batch_size,num_workers=a.workers,pin_memory=device.type=="cuda")
    train_loader=DataLoader(train_ds,shuffle=True,generator=generator,**options)
    val_loader=DataLoader(val_ds,shuffle=False,**options)
    model=create_model(a.model,dropout=a.dropout,base_channels=config["base_channels"],pretrained=a.pretrained and not prior).to(device)
    optimizer=create_optimizer(a.optimizer,model.parameters(),lr=a.lr,
                               weight_decay=a.weight_decay)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="max",factor=.5,patience=3)
    scaler=torch.amp.GradScaler("cuda",enabled=amp)
    history=[]
    best=-1.
    stale=0
    start=1
    if prior:
        model.load_state_dict(prior["model_state_dict"])
        optimizer.load_state_dict(prior["optimizer_state_dict"])
        scheduler.load_state_dict(prior["scheduler_state_dict"])
        scaler.load_state_dict(prior["scaler_state_dict"])
        best,stale,start=prior["best_val_dice"],prior["stale_epochs"],prior["epoch"]+1
        history=prior["history"]
        if a.epochs<start:
            raise ValueError(f"--epochs must be >= {start} to resume.")
    print(f"Run: {config['run_name']} | Model: {a.model} | Device : {device}")
    if device.type=="cuda":
        print(f"GPU : {torch.cuda.get_device_name(0)} | AMP : {amp}")
    print(f"Train : {len(train_ds)} | Validation : {len(val_ds)} | Image size: {a.image_size}² | Batch : {a.batch_size}")
    print(f"Parameters: {sum(x.numel() for x in model.parameters()):,} | Dropout : {a.dropout} | Augmentation : {not a.no_augment} | Normalization: {norm}")
    print(f"Optimizer: {a.optimizer} | Initial LR: {a.lr:g} | Weight decay: {a.weight_decay:g}")
    print(f"Loss configuration: {loss_settings}")
    write_json(a.out/"config.json",{**config,"normalization":norm,"torch_version":str(torch.__version__),"epochs_requested":a.epochs})
    for epoch in range(start,a.epochs+1):
        seed_all(a.seed+epoch)
        generator.manual_seed(a.seed+epoch)
        t=time.perf_counter()
        lr=optimizer.param_groups[0]["lr"]
        tr=run_epoch(model,train_loader,device,optimizer,scaler,amp,epoch,a.epochs,criterion)
        va=run_epoch(model,val_loader,device,amp=amp,epoch=epoch,epochs=a.epochs,loss_function=criterion)
        scheduler.step(va["dice"])
        improved=va["dice"]>best
        if improved:
            best=va["dice"]
            stale=0
        else:
            stale+=1
        record={"epoch":epoch,**{f"train_{k}":v for k,v in tr.items()},
                **{f"val_{k}":v for k,v in va.items()},"lr":lr,"next_lr":optimizer.param_groups[0]["lr"],
                "seconds":round(time.perf_counter()-t,2)}
        history.append(record)
        ckpt={**config,"config":config,"normalization":norm,"epoch":epoch,"model_state_dict":model.state_dict(),
              "optimizer_state_dict":optimizer.state_dict(),"scheduler_state_dict":scheduler.state_dict(),
              "scaler_state_dict":scaler.state_dict(),"val_dice":va["dice"],"val_iou":va["iou"],
              "best_val_dice":best,"stale_epochs":stale,"history":history}
        atomic_save(ckpt,a.out/"last_model.pt")
        if improved:
            atomic_save(ckpt,a.out/"best_model.pt")
        save_history(history,a.out)
        print(f"Epoch {epoch:03d}: train loss={tr['loss']:.4f} | val loss={va['loss']:.4f} | val Dice={va['dice']:.4f} | val IoU={va['iou']:.4f} | best={best:.4f} | LR={lr:.2e} | {record['seconds']:.1f}s {'[BEST]' if improved else ''}")
        if a.preview_every and a.preview_count and (epoch%a.preview_every==0 or improved):
            preview_epoch(model,val_ds,device,sample,a.out/"previews"/f"epoch_{epoch:03d}.png",f"{config['run_name']} — validation epoch {epoch} (model resolution)")
        if a.patience and stale>=a.patience:
            print(f"Early stopping after {stale} epochs without improvement.")
            break
    print(f"Finished: best validation Dice {best:.4f} | {a.out/'best_model.pt'}")

if __name__=="__main__":
    main()
