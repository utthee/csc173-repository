
"""finetune.py - Fine-tune the LandCover.ai model on labeled Philippine chips."""

import argparse
import json
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

from dataset import LandCoverBinary, denormalize, get_eval_transforms, get_train_transforms
from evaluate import metrics_from_counts, predict_probs, run_split
from train import BCEDiceLoss, build_model, seed_everything

# ----------------------------- CONFIG ---------------------------------
BASE_CKPT = Path("outputs/checkpoints/best_model.pth")
PH_DIR = Path("data/ph")
OUT_DIR = Path("outputs/finetune")
EPOCHS = 10
STEPS_PER_EPOCH = 50
BATCH_SIZE = 8
LR = 5e-5
WEIGHT_DECAY = 1e-4
PH_FRACTION = 0.3
THRESHOLD = 0.45
NUM_WORKERS = 4
MIN_TRAIN_CHIPS = 5
SEED = 42
# ----------------------------------------------------------------------


class PHDataset(Dataset):
    """Philippine chips with human-corrected masks (0/255 PNG)."""

    def __init__(self, split, transform):
        lst = PH_DIR / f"{split}.txt"
        all_names = [n.strip() for n in lst.read_text().splitlines() if n.strip()] \
            if lst.exists() else []
        self.names = [n for n in all_names if (PH_DIR / "labels_done" / f"{n}_m.png").exists()]
        self.total = len(all_names)
        self.transform = transform

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        img = cv2.cvtColor(cv2.imread(str(PH_DIR / "chips" / f"{name}.jpg")), cv2.COLOR_BGR2RGB)
        m = cv2.imread(str(PH_DIR / "labels_done" / f"{name}_m.png"), cv2.IMREAD_UNCHANGED)
        if m.ndim == 3:
            m = cv2.cvtColor(m[..., :3], cv2.COLOR_BGR2GRAY)
        mask = (m > 127).astype(np.uint8)
        out = self.transform(image=img, mask=mask)
        return out["image"], out["mask"].unsqueeze(0).float(), name


def location_of(name):
    """'test_Screenshot 2026-12-13 175224_r0c1' -> 'Screenshot 2026-12-13 175224'."""
    return name.split("_", 1)[1].rsplit("_r", 1)[0]


def load_model(device, path=BASE_CKPT):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ck["config"]["encoder"], encoder_weights=None)
    model.load_state_dict(ck["model"])
    return model.to(device), ck["config"]


@torch.no_grad()
def eval_ph(model, ds, device):
    """Overall + per-location metrics, and per-chip probability maps."""
    model.eval()
    use_amp = device.type == "cuda"
    total = np.zeros(4, dtype=np.int64)
    per_loc, probs = {}, {}
    for i in range(len(ds)):
        img, mask, name = ds[i]
        p = predict_probs(model, img.unsqueeze(0).to(device), False, use_amp)[0, 0].cpu().numpy()
        probs[name] = p
        pred, gt = p > THRESHOLD, mask[0].numpy() > 0.5
        c = np.array([(pred & gt).sum(), (pred & ~gt).sum(), (~pred & gt).sum(), (~pred & ~gt).sum()])
        total += c
        loc = location_of(name)
        per_loc[loc] = per_loc.get(loc, np.zeros(4, dtype=np.int64)) + c
    return (metrics_from_counts(*total),
            {k: metrics_from_counts(*v) for k, v in per_loc.items()}, probs)


def train(model, ph_train, device, args):
    lc_train = LandCoverBinary("train", transform=get_train_transforms())
    data = ConcatDataset([ph_train, lc_train])
    n_ph, n_lc = len(ph_train), len(lc_train)
    weights = np.concatenate([np.full(n_ph, args.ph_fraction / n_ph),
                              np.full(n_lc, (1 - args.ph_fraction) / n_lc)])
    sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double),
                                    num_samples=STEPS_PER_EPOCH * BATCH_SIZE, replacement=True)
    loader = DataLoader(data, batch_size=BATCH_SIZE, sampler=sampler, drop_last=True,
                        num_workers=NUM_WORKERS, pin_memory=device.type == "cuda",
                        persistent_workers=NUM_WORKERS > 0)

    loss_fn = BCEDiceLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.1)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    losses = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, n, t0 = 0.0, 0, time.time()
        for img, mask, _ in tqdm(loader, desc=f"  epoch {epoch}", leave=False):
            img, mask = img.to(device, non_blocking=True), mask.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(model(img), mask)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * img.size(0)
            n += img.size(0)
        sched.step()
        losses.append(total / n)
        print(f"Epoch {epoch:>2}/{args.epochs} | loss {total / n:.4f} | {time.time() - t0:.0f}s")
    return losses


def comparison_figure(ds, before, after, path):
    """One chip per test location (the one with the most manmade pixels)."""
    best = {}
    for i, name in enumerate(ds.names):
        frac = (cv2.imread(str(PH_DIR / "labels_done" / f"{name}_m.png"), 0) > 127).mean()
        loc = location_of(name)
        if loc not in best or frac > best[loc][1]:
            best[loc] = (i, frac)
    rows = [best[k][0] for k in sorted(best)][:4]
    fig, axes = plt.subplots(len(rows), 4, figsize=(14, 3.6 * len(rows)))
    axes = np.atleast_2d(axes)
    for r, i in enumerate(rows):
        img, mask, name = ds[i]
        gt = mask[0].numpy() > 0.5
        panels = [(denormalize(img), location_of(name)), (gt, "ground truth")]
        for label, probs in (("before", before), ("after", after)):
            pred = probs[name] > THRESHOLD
            iou = (pred & gt).sum() / max((pred | gt).sum(), 1)
            panels.append((pred, f"{label} fine-tuning (IoU {iou:.2f})"))
        for c, (im, title) in enumerate(panels):
            if im.ndim == 2:
                axes[r, c].imshow(im.astype(np.uint8), cmap="gray", vmin=0, vmax=1)
            else:
                axes[r, c].imshow(im)
            axes[r, c].set_title(title, fontsize=9)
            axes[r, c].axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--ph-fraction", type=float, default=PH_FRACTION)
    args = ap.parse_args()
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ph_train = PHDataset("train", get_train_transforms())
    ph_test = PHDataset("test", get_eval_transforms())
    print(f"Labeled Philippine chips: train {len(ph_train)}/{ph_train.total}, "
          f"test {len(ph_test)}/{ph_test.total}")
    if len(ph_train) < MIN_TRAIN_CHIPS:
        raise SystemExit(f"Need at least {MIN_TRAIN_CHIPS} labeled train chips - keep labeling.")
    if len(ph_test) == 0:
        raise SystemExit("No labeled test chips - label the test chips first.")
    if len(ph_test) < ph_test.total:
        print(f"[warn] only {len(ph_test)} of {ph_test.total} test chips are labeled; "
              f"results use those only.")

    # ---- BEFORE ----
    model, _ = load_model(device)
    print("\nEvaluating the original model ...")
    ph_before, loc_before, probs_before = eval_ph(model, ph_test, device)
    lc_before = metrics_from_counts(*run_split(model, "test", device, [THRESHOLD], tta=False)[0][0])

    # ---- FINE-TUNE ----
    print(f"\nFine-tuning: {args.epochs} epochs x {STEPS_PER_EPOCH} steps, lr {args.lr}, "
          f"{int(100 * args.ph_fraction)}% Philippine chips per batch")
    losses = train(model, ph_train, device, args)

    # ---- AFTER ----
    print("\nEvaluating the fine-tuned model ...")
    ph_after, loc_after, probs_after = eval_ph(model, ph_test, device)
    lc_after = metrics_from_counts(*run_split(model, "test", device, [THRESHOLD], tta=False)[0][0])

    torch.save({"model": model.state_dict(),
                "config": torch.load(BASE_CKPT, map_location="cpu", weights_only=False)["config"],
                "epoch": "finetuned_ph", "finetune": vars(args)},
               OUT_DIR / "finetuned_ph.pth")

    # ---- REPORT ----
    keys = [("miou", "mIoU"), ("iou_manmade", "IoU manmade"), ("f1_manmade", "F1 manmade"),
            ("precision", "Precision"), ("recall", "Recall")]
    print(f"\n{'':<26}" + "".join(f"{lbl:>13}" for _, lbl in keys))
    for label, m in [("Philippine test - before", ph_before), ("Philippine test - after", ph_after),
                     ("LandCover test - before", lc_before), ("LandCover test - after", lc_after)]:
        print(f"{label:<26}" + "".join(f"{m[k]:>13.4f}" for k, _ in keys))

    print("\nPhilippine test, manmade IoU per location (before -> after):")
    for loc in sorted(loc_before):
        print(f"  {loc:<32} {loc_before[loc]['iou_manmade']:.3f} -> {loc_after[loc]['iou_manmade']:.3f}")

    results = {"settings": {**vars(args), "steps_per_epoch": STEPS_PER_EPOCH,
                            "threshold": THRESHOLD, "ph_train_chips": len(ph_train),
                            "ph_test_chips": len(ph_test)},
               "ph_test": {"before": ph_before, "after": ph_after},
               "ph_test_per_location": {k: {"before": loc_before[k], "after": loc_after[k]}
                                        for k in loc_before},
               "landcover_test": {"before": lc_before, "after": lc_after},
               "train_loss": losses}
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2))

    comparison_figure(ph_test, probs_before, probs_after, OUT_DIR / "comparison.png")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(range(1, len(losses) + 1), losses, marker="o")
    ax.set_xlabel("epoch")
    ax.set_ylabel("BCE + Dice loss")
    ax.set_title("Fine-tuning loss")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "training_loss.png", dpi=110)
    plt.close(fig)
    print(f"\nSaved model, results and figures to {OUT_DIR}/")


if __name__ == "__main__":
    main()
