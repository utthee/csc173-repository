
"""train.py - Train a U-Net for Manmade vs Natural segmentation on LandCover.ai."""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from tqdm import tqdm

from dataset import (LandCoverBinary, get_eval_transforms, get_train_transforms,
                     make_sample_weights)

# ----------------------------- CONFIG ---------------------------------
CONFIG = {
    "encoder": "resnet34",         
    "encoder_weights": "imagenet",
    "epochs": 30,
    "batch_size": 8,
    "accum": 1,                     # gradient accumulation steps
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "num_workers": 4,               
    "oversample_boost": 2.0,        # chips with manmade pixels drawn 2x as often
    "bce_weight": 0.5,
    "dice_weight": 0.5,
    "threshold": 0.5,
    "patience": 8,                  # early stopping on val mIoU (0 = off)
    "seed": 42,
    "amp": True,
    "out_dir": "outputs",
}
# ----------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--encoder")
    p.add_argument("--encoder-weights")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--accum", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--limit", type=int, default=0,
                   help="use only N train / N//4 val chips (smoke test)")
    p.add_argument("--resume", action="store_true",
                   help="continue from outputs/checkpoints/last.pth")
    args = p.parse_args()
    cfg = dict(CONFIG)
    for k, v in vars(args).items():
        if k in cfg and v is not None:
            cfg[k] = v
    if cfg["encoder_weights"] in ("none", "None", ""):
        cfg["encoder_weights"] = None
    return cfg, args


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(encoder, encoder_weights="imagenet"):
    return smp.Unet(encoder_name=encoder, encoder_weights=encoder_weights,
                    in_channels=3, classes=1)


class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = smp.losses.DiceLoss(mode="binary", from_logits=True)
        self.wb, self.wd = bce_weight, dice_weight

    def forward(self, logits, target):
        return self.wb * self.bce(logits, target) + self.wd * self.dice(logits, target)


class ConfusionMeter:
    """Accumulates TP/FP/FN/TN over the whole dataset (not per-image averages)."""

    def __init__(self):
        self.tp = self.fp = self.fn = self.tn = 0

    @torch.no_grad()
    def update(self, logits, target, threshold=0.5):
        pred = (torch.sigmoid(logits.float()) > threshold)
        tgt = target > 0.5
        self.tp += (pred & tgt).sum().item()
        self.fp += (pred & ~tgt).sum().item()
        self.fn += (~pred & tgt).sum().item()
        self.tn += (~pred & ~tgt).sum().item()

    def compute(self):
        eps = 1e-7
        tp, fp, fn, tn = self.tp, self.fp, self.fn, self.tn
        iou_man = tp / (tp + fp + fn + eps)
        iou_nat = tn / (tn + fn + fp + eps)
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        return {
            "iou_manmade": iou_man,
            "iou_natural": iou_nat,
            "miou": (iou_man + iou_nat) / 2,
            "f1_manmade": 2 * tp / (2 * tp + fp + fn + eps),
            "precision": precision,
            "recall": recall,
            "pixel_acc": (tp + tn) / (tp + fp + fn + tn + eps),
        }


def make_loaders(cfg, args):
    train_ds = LandCoverBinary("train", transform=get_train_transforms())
    val_ds = LandCoverBinary("val", transform=get_eval_transforms())

    weights = make_sample_weights(train_ds.manmade_fractions(), cfg["oversample_boost"])
    if args.limit:
        train_idx = list(range(min(args.limit, len(train_ds))))
        weights = weights[train_idx]
        train_ds = Subset(train_ds, train_idx)
        val_ds = Subset(val_ds, list(range(min(max(args.limit // 4, 1), len(val_ds)))))

    sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double),
                                    num_samples=len(train_ds), replacement=True)
    nw = cfg["num_workers"]
    common = dict(num_workers=nw, pin_memory=torch.cuda.is_available(),
                  persistent_workers=nw > 0)
    train_dl = DataLoader(train_ds, batch_size=cfg["batch_size"], sampler=sampler,
                          drop_last=True, **common)
    val_dl = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, **common)
    return train_dl, val_dl


def train_one_epoch(model, loader, loss_fn, optimizer, scaler, device, cfg):
    model.train()
    use_amp = cfg["amp"] and device.type == "cuda"
    meter, total_loss, n = ConfusionMeter(), 0.0, 0
    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(loader, desc="  train", leave=False)
    for step, (img, mask, _) in enumerate(pbar, 1):
        img = img.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(img)
            loss = loss_fn(logits, mask)
        scaler.scale(loss / cfg["accum"]).backward()
        if step % cfg["accum"] == 0 or step == len(loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        total_loss += loss.item() * img.size(0)
        n += img.size(0)
        meter.update(logits, mask, cfg["threshold"])
        pbar.set_postfix(loss=f"{total_loss / n:.4f}")
    return total_loss / n, meter.compute()


@torch.no_grad()
def validate(model, loader, loss_fn, device, cfg):
    model.eval()
    use_amp = cfg["amp"] and device.type == "cuda"
    meter, total_loss, n = ConfusionMeter(), 0.0, 0
    for img, mask, _ in tqdm(loader, desc="  val  ", leave=False):
        img = img.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(img)
            loss = loss_fn(logits, mask)
        total_loss += loss.item() * img.size(0)
        n += img.size(0)
        meter.update(logits, mask, cfg["threshold"])
    return total_loss / n, meter.compute()


def plot_history(history, out_path):
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    axes[0].plot(ep, [h["train_loss"] for h in history], label="train")
    axes[0].plot(ep, [h["val_loss"] for h in history], label="val")
    axes[0].set_title("BCE + Dice loss")
    axes[1].plot(ep, [h["train_iou_manmade"] for h in history], label="train manmade")
    axes[1].plot(ep, [h["val_iou_manmade"] for h in history], label="val manmade")
    axes[1].plot(ep, [h["val_miou"] for h in history], "--", label="val mean IoU")
    axes[1].axhline(0.80, color="gray", lw=0.8, ls=":", label="mIoU target 0.80")
    axes[1].set_title("IoU")
    axes[2].plot(ep, [h["val_f1_manmade"] for h in history], label="F1 (Dice)")
    axes[2].plot(ep, [h["val_precision"] for h in history], label="precision")
    axes[2].plot(ep, [h["val_recall"] for h in history], label="recall")
    axes[2].set_title("Validation - manmade class")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=110)
    plt.close(fig)


def main():
    cfg, args = parse_args()
    seed_everything(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    out = Path(cfg["out_dir"])
    ckpt_dir, plot_dir = out / "checkpoints", out / "plots"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})"
                                 if device.type == "cuda" else ""))
    print("Config:", json.dumps(cfg))

    train_dl, val_dl = make_loaders(cfg, args)
    print(f"Train batches/epoch: {len(train_dl)} | Val batches: {len(val_dl)}")

    model = build_model(cfg["encoder"], cfg["encoder_weights"]).to(device)
    loss_fn = BCEDiceLoss(cfg["bce_weight"], cfg["dice_weight"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                  weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["epochs"], eta_min=cfg["lr"] * 0.01)
    scaler = torch.amp.GradScaler(device.type,
                                  enabled=cfg["amp"] and device.type == "cuda")

    start_epoch, best_miou, history, bad_epochs = 1, -1.0, [], 0
    last_path, best_path = ckpt_dir / "last.pth", ckpt_dir / "best_model.pth"
    if args.resume:
        if not last_path.exists():
            raise FileNotFoundError(f"--resume given but {last_path} not found")
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best_miou = ck["epoch"] + 1, ck["best_miou"]
        history, bad_epochs = ck["history"], ck.get("bad_epochs", 0)
        print(f"Resumed from epoch {ck['epoch']} (best mIoU {best_miou:.4f})")

    for epoch in range(start_epoch, cfg["epochs"] + 1):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        tr_loss, tr_m = train_one_epoch(model, train_dl, loss_fn, optimizer,
                                        scaler, device, cfg)
        va_loss, va_m = validate(model, val_dl, loss_fn, device, cfg)
        scheduler.step()

        row = {"epoch": epoch, "lr": lr, "train_loss": tr_loss, "val_loss": va_loss,
               "train_iou_manmade": tr_m["iou_manmade"],
               **{f"val_{k}": v for k, v in va_m.items()},
               "time_s": time.time() - t0}
        history.append(row)

        improved = va_m["miou"] > best_miou
        if improved:
            best_miou, bad_epochs = va_m["miou"], 0
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch,
                        "val_metrics": va_m}, best_path)
        else:
            bad_epochs += 1

        print(f"Epoch {epoch:>3}/{cfg['epochs']} | {row['time_s'] / 60:.1f} min | "
              f"loss {tr_loss:.4f}/{va_loss:.4f} | "
              f"val IoU manmade {va_m['iou_manmade']:.4f} mIoU {va_m['miou']:.4f} "
              f"F1 {va_m['f1_manmade']:.4f} P {va_m['precision']:.3f} "
              f"R {va_m['recall']:.3f}" + ("  * best" if improved else ""))

        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "best_miou": best_miou, "history": history,
                    "bad_epochs": bad_epochs, "config": cfg}, last_path)
        with open(out / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            w.writeheader()
            w.writerows(history)
        plot_history(history, plot_dir / "training_curves.png")

        if cfg["patience"] and bad_epochs >= cfg["patience"]:
            print(f"Early stopping: no mIoU improvement for {bad_epochs} epochs.")
            break

    print(f"\nDone. Best val mIoU {best_miou:.4f} -> {best_path}")
    if device.type == "cuda":
        print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()