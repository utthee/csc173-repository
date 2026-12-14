
"""evaluate.py - Final evaluation of the trained model on the held-out test set."""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import LandCoverBinary, denormalize, get_eval_transforms
from train import build_model

# ----------------------------- CONFIG ---------------------------------
CHECKPOINT = Path("outputs/checkpoints/best_model.pth")
OUT_DIR = Path("outputs/evaluation")
BATCH_SIZE = 8
NUM_WORKERS = 4
THRESHOLDS = np.round(np.arange(0.30, 0.71, 0.05), 2)   # swept on val
N_EXAMPLES = 4                                          # best / worst chips shown
CLASS_NAMES = {0: "background", 1: "building", 2: "woodland", 3: "water", 4: "road"}
# ----------------------------------------------------------------------


def load_model(device):
    ck = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    model = build_model(ck["config"]["encoder"], encoder_weights=None)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    print(f"Loaded {CHECKPOINT} (epoch {ck['epoch']}, encoder {ck['config']['encoder']})")
    return model


@torch.no_grad()
def predict_probs(model, img, tta, use_amp):
    """Sigmoid probabilities [B,1,H,W]; TTA averages 4 flip variants."""
    def run(x):
        with torch.autocast(device_type=x.device.type, dtype=torch.float16,
                            enabled=use_amp):
            return torch.sigmoid(model(x).float())
    if not tta:
        return run(img)
    p = run(img)
    p += run(img.flip(-1)).flip(-1)
    p += run(img.flip(-2)).flip(-2)
    p += run(img.flip(-1, -2)).flip(-1, -2)
    return p / 4


def metrics_from_counts(tp, fp, fn, tn):
    eps = 1e-7
    iou_m = tp / (tp + fp + fn + eps)
    iou_n = tn / (tn + fn + fp + eps)
    f1_m = 2 * tp / (2 * tp + fp + fn + eps)
    f1_n = 2 * tn / (2 * tn + fn + fp + eps)
    return {
        "iou_manmade": iou_m, "iou_natural": iou_n, "miou": (iou_m + iou_n) / 2,
        "f1_manmade": f1_m, "f1_natural": f1_n, "mean_f1": (f1_m + f1_n) / 2,
        "precision": tp / (tp + fp + eps), "recall": tp / (tp + fn + eps),
        "pixel_acc": (tp + tn) / (tp + fp + fn + tn + eps),
        "counts": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)},
    }


@torch.no_grad()
def run_split(model, split, device, thresholds, tta, per_chip_at=None):
    """One pass over a split. Returns confusion counts per threshold, plus
    per-original-class stats and per-chip IoU at threshold `per_chip_at`."""
    ds = LandCoverBinary(split, transform=get_eval_transforms())
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                    num_workers=NUM_WORKERS, pin_memory=device.type == "cuda")
    use_amp = device.type == "cuda"
    th = torch.as_tensor(thresholds, device=device).view(-1, 1, 1, 1, 1)
    counts = np.zeros((len(thresholds), 4), dtype=np.int64)       # tp fp fn tn
    cls_total = np.zeros(5, dtype=np.int64)
    cls_pred_man = np.zeros(5, dtype=np.int64)
    per_chip = {}

    for img, mask, names in tqdm(dl, desc=f"{split}{' +TTA' if tta else ''}", leave=False):
        img, mask = img.to(device, non_blocking=True), mask.to(device) > 0.5
        prob = predict_probs(model, img, tta, use_amp)
        pred_all = prob.unsqueeze(0) > th                          # [T,B,1,H,W]
        m = mask.unsqueeze(0)
        counts[:, 0] += (pred_all & m).sum(dim=(1, 2, 3, 4)).cpu().numpy()
        counts[:, 1] += (pred_all & ~m).sum(dim=(1, 2, 3, 4)).cpu().numpy()
        counts[:, 2] += (~pred_all & m).sum(dim=(1, 2, 3, 4)).cpu().numpy()
        counts[:, 3] += (~pred_all & ~m).sum(dim=(1, 2, 3, 4)).cpu().numpy()

        if per_chip_at is not None:
            pred = (prob > per_chip_at).cpu().numpy()[:, 0]
            for b, name in enumerate(names):
                raw = cv2.imread(str(ds.chips_dir / f"{name}_m.png"), cv2.IMREAD_GRAYSCALE)
                cls_total += np.bincount(raw.ravel(), minlength=5)
                cls_pred_man += np.bincount(raw[pred[b]].ravel(), minlength=5)
                g = mask[b, 0].cpu().numpy()
                tp = (pred[b] & g).sum()
                union = (pred[b] | g).sum()
                per_chip[name] = (float(tp / union) if union else 1.0, float(g.mean()))

    per_class = {CLASS_NAMES[c]: {"pixels": int(cls_total[c]),
                                  "predicted_manmade": round(float(cls_pred_man[c] / max(cls_total[c], 1)), 4)}
                 for c in range(5)}
    return counts, per_class, per_chip, ds


def plot_confusion(c, path):
    mat = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]], dtype=float)
    norm = mat / mat.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    labels = ["Natural", "Manmade"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground truth")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{norm[i, j]:.3f}\n({mat[i, j] / 1e6:.1f}M px)", ha="center",
                    va="center", color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
    ax.set_title("Test confusion matrix (row-normalized)")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)


@torch.no_grad()
def plot_examples(model, ds, names, title, threshold, tta, device, path):
    """Rows: image | ground truth | prediction | error map (TP yellow, FP red, FN blue)."""
    idx = {n: i for i, n in enumerate(ds.names)}
    fig, axes = plt.subplots(len(names), 4, figsize=(14, 3.6 * len(names)))
    axes = np.atleast_2d(axes)
    for r, name in enumerate(names):
        img, mask, _ = ds[idx[name]]
        prob = predict_probs(model, img.unsqueeze(0).to(device), tta, device.type == "cuda")
        pred = (prob[0, 0] > threshold).cpu().numpy()
        gt = mask[0].numpy() > 0.5
        err = np.zeros((*gt.shape, 3), dtype=np.uint8)
        err[pred & gt] = (255, 220, 0)
        err[pred & ~gt] = (230, 40, 40)
        err[~pred & gt] = (40, 90, 230)
        iou = (pred & gt).sum() / max((pred | gt).sum(), 1)
        panels = [(denormalize(img), name), (gt, "ground truth"),
                  (pred, f"prediction (IoU {iou:.3f})"), (err, "TP yellow / FP red / FN blue")]
        for c, (im, t) in enumerate(panels):
            if im.ndim == 2:
                axes[r, c].imshow(im.astype(np.uint8), cmap="gray", vmin=0, vmax=1)
            else:
                axes[r, c].imshow(im)
            axes[r, c].set_title(t, fontsize=9)
            axes[r, c].axis("off")
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-tta", action="store_true")
    args = ap.parse_args()
    tta = not args.no_tta
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = load_model(device)

    # 1) Threshold tuning on validation
    val_counts, _, _, _ = run_split(model, "val", device, THRESHOLDS, tta)
    val_ious = [metrics_from_counts(*c)["iou_manmade"] for c in val_counts]
    best_t = float(THRESHOLDS[int(np.argmax(val_ious))])
    print("\nValidation threshold sweep (manmade IoU):")
    print("  " + "  ".join(f"{t:.2f}:{v:.4f}" for t, v in zip(THRESHOLDS, val_ious)))
    print(f"  -> tuned threshold = {best_t:.2f}")

    # 2) Test set: TTA (or not) at all thresholds; plain run for comparison
    test_counts, per_class, per_chip, ds = run_split(
        model, "test", device, THRESHOLDS, tta, per_chip_at=best_t)
    results = {
        "checkpoint": str(CHECKPOINT), "tta": tta, "tuned_threshold": best_t,
        "test_at_0.5": metrics_from_counts(*test_counts[list(THRESHOLDS).index(0.5)]),
        "test_at_tuned": metrics_from_counts(*test_counts[list(THRESHOLDS).index(best_t)]),
        "per_original_class_at_tuned": per_class,
    }
    if tta:
        plain_counts, _, _, _ = run_split(model, "test", device, [0.5], tta=False)
        results["test_no_tta_at_0.5"] = metrics_from_counts(*plain_counts[0])

    # 3) Print report table
    rows = [("No TTA, t=0.5", results.get("test_no_tta_at_0.5")),
            (f"{'TTA' if tta else 'No TTA'}, t=0.5", results["test_at_0.5"]),
            (f"{'TTA' if tta else 'No TTA'}, t={best_t:.2f}", results["test_at_tuned"])]
    keys = ["miou", "iou_manmade", "iou_natural", "mean_f1", "f1_manmade",
            "precision", "recall", "pixel_acc"]
    print(f"\nTEST SET ({len(ds)} chips)")
    print(f"{'setting':<18}" + "".join(f"{k:>12}" for k in keys))
    for label, m in rows:
        if m is not None:
            print(f"{label:<18}" + "".join(f"{m[k]:>12.4f}" for k in keys))

    print(f"\nPer original class (t={best_t:.2f}) - share of pixels predicted MANMADE:")
    for name, s in per_class.items():
        kind = "recall" if name in ("building", "road") else "false-positive rate"
        print(f"  {name:<11} {100 * s['predicted_manmade']:6.2f}%   ({kind})")

    (OUT_DIR / "test_results.json").write_text(json.dumps(results, indent=2))
    plot_confusion(results["test_at_tuned"]["counts"], OUT_DIR / "confusion_matrix.png")

    # 4) Best / worst chips among those with meaningful manmade content
    cand = [(n, iou) for n, (iou, frac) in per_chip.items() if frac >= 0.05]
    if len(cand) < 2 * N_EXAMPLES:
        cand = [(n, iou) for n, (iou, _) in per_chip.items()]
    cand.sort(key=lambda x: x[1])
    k = min(N_EXAMPLES, max(len(cand) // 2, 1))
    plot_examples(model, ds, [n for n, _ in cand[-k:]][::-1], "Best test chips",
                  best_t, tta, device, OUT_DIR / "examples_best.png")
    plot_examples(model, ds, [n for n, _ in cand[:k]], "Worst test chips",
                  best_t, tta, device, OUT_DIR / "examples_worst.png")
    print(f"\nSaved results, confusion matrix and example figures to {OUT_DIR}/")


if __name__ == "__main__":
    main()