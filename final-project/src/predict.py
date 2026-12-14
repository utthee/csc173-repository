
"""predict.py - Run the trained model on any aerial image (any size) and save:"""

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

from dataset import IMAGENET_MEAN, IMAGENET_STD
from evaluate import predict_probs
from train import build_model

# ----------------------------- CONFIG ---------------------------------
CHECKPOINT = Path("outputs/checkpoints/best_model.pth")
OUT_DIR = Path("outputs/predictions")
EVAL_RESULTS = Path("outputs/evaluation/test_results.json")   # tuned threshold
TILE = 512
OVERLAP = 128
BATCH_SIZE = 8
ALPHA = 0.40                       # overlay opacity
MANMADE_RGB = (230, 30, 30)        # red
NATURAL_RGB = (30, 180, 60)        # green
IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
# ----------------------------------------------------------------------


def default_threshold():
    if EVAL_RESULTS.exists():
        return float(json.loads(EVAL_RESULTS.read_text())["tuned_threshold"])
    return 0.5


def load_model(device, ckpt_path):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(ck["config"]["encoder"], encoder_weights=None)
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


def blend_window(size):
    """2D weight map: high in the tile centre, low (not zero) at the edges."""
    w1 = 0.1 + 0.9 * np.hanning(size)
    return np.outer(w1, w1).astype(np.float32)


@torch.no_grad()
def predict_large(model, img_rgb, device, tta):
    """Sliding-window prediction; returns HxW manmade probability map."""
    h, w = img_rgb.shape[:2]
    stride = TILE - OVERLAP
    H = TILE if h <= TILE else int(np.ceil((h - TILE) / stride)) * stride + TILE
    W = TILE if w <= TILE else int(np.ceil((w - TILE) / stride)) * stride + TILE
    pad_b, pad_r = H - h, W - w
    border = cv2.BORDER_REFLECT_101 if (pad_b < h and pad_r < w) else cv2.BORDER_CONSTANT
    padded = cv2.copyMakeBorder(img_rgb, 0, pad_b, 0, pad_r, border)

    mean = np.array(IMAGENET_MEAN, dtype=np.float32) * 255
    std = np.array(IMAGENET_STD, dtype=np.float32) * 255
    win = blend_window(TILE)
    prob_sum = np.zeros((H, W), dtype=np.float32)
    weight_sum = np.zeros((H, W), dtype=np.float32)
    coords = [(y, x) for y in range(0, H - TILE + 1, stride)
              for x in range(0, W - TILE + 1, stride)]
    use_amp = device.type == "cuda"

    for i in range(0, len(coords), BATCH_SIZE):
        batch = coords[i:i + BATCH_SIZE]
        tiles = np.stack([(padded[y:y + TILE, x:x + TILE].astype(np.float32) - mean) / std
                          for y, x in batch])
        x_t = torch.from_numpy(tiles).permute(0, 3, 1, 2).to(device)
        probs = predict_probs(model, x_t, tta, use_amp)[:, 0].cpu().numpy()
        for (y, x), p in zip(batch, probs):
            prob_sum[y:y + TILE, x:x + TILE] += p * win
            weight_sum[y:y + TILE, x:x + TILE] += win
    return (prob_sum / weight_sum)[:h, :w]


def make_overlay(img_rgb, mask):
    color = np.empty_like(img_rgb)
    color[:] = NATURAL_RGB
    color[mask] = MANMADE_RGB
    return cv2.addWeighted(img_rgb, 1 - ALPHA, color, ALPHA, 0)


def save_outputs(name, img_rgb, mask, overlay, out_dir):
    pct = 100 * mask.mean()
    cv2.imwrite(str(out_dir / f"{name}_mask.png"), mask.astype(np.uint8) * 255)
    cv2.imwrite(str(out_dir / f"{name}_overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    # Side-by-side figure (downsized for very large inputs)
    h, w = mask.shape
    s = min(1.0, 1500 / max(h, w))
    small = lambda a, interp: cv2.resize(a, (int(w * s), int(h * s)), interpolation=interp) if s < 1 else a
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.4 * h / w + 0.8))
    axes[0].imshow(small(img_rgb, cv2.INTER_AREA))
    axes[0].set_title("Original aerial image")
    axes[1].imshow(small(mask.astype(np.uint8), cv2.INTER_NEAREST), cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(f"Predicted mask (white = manmade, {pct:.1f}%)")
    axes[2].imshow(small(overlay, cv2.INTER_AREA))
    axes[2].set_title("Overlay: red = manmade, green = natural")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / f"{name}_result.png", dpi=100)
    plt.close(fig)
    return pct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="image file or folder of images")
    ap.add_argument("--checkpoint", default=str(CHECKPOINT))
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--threshold", type=float, default=None,
                    help="default: tuned value from evaluate.py, else 0.5")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="resize input before inference to match the 25-50 cm/px "
                         "training resolution (e.g. 0.5 for ~12 cm drone imagery)")
    args = ap.parse_args()

    inp = Path(args.input)
    paths = sorted(p for p in inp.iterdir() if p.suffix.lower() in IMG_EXTS) \
        if inp.is_dir() else [inp]
    if not paths:
        raise FileNotFoundError(f"No images found at {inp}")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device, args.checkpoint)
    thr = args.threshold if args.threshold is not None else default_threshold()
    print(f"Device {device} | threshold {thr:.2f} | TTA {not args.no_tta} | scale {args.scale}")

    for path in paths:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            print(f"  [skip] cannot read {path}")
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        t0 = time.time()
        work = img_rgb
        if args.scale != 1.0:
            work = cv2.resize(img_rgb, None, fx=args.scale, fy=args.scale,
                              interpolation=cv2.INTER_AREA)
        prob = predict_large(model, work, device, tta=not args.no_tta)
        if args.scale != 1.0:
            prob = cv2.resize(prob, (img_rgb.shape[1], img_rgb.shape[0]),
                              interpolation=cv2.INTER_LINEAR)
        mask = prob > thr
        pct = save_outputs(path.stem, img_rgb, mask, make_overlay(img_rgb, mask), out_dir)
        print(f"  {path.name}: {img_rgb.shape[1]}x{img_rgb.shape[0]} px, "
              f"manmade {pct:.1f}%  ({time.time() - t0:.1f}s) -> {out_dir / (path.stem + '_result.png')}")


if __name__ == "__main__":
    main()