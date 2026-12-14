
"""prepare_data.py - Slice LandCover.ai orthophotos into 512x512 chips."""

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

# ----------------------------- CONFIG ---------------------------------
RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
TILE_SIZE = 512
JPEG_QUALITY = 95
OVERWRITE = False
MANMADE_CLASSES = (1, 4)
CLASS_NAMES = {0: "background", 1: "building", 2: "woodland", 3: "water", 4: "road"}
# ----------------------------------------------------------------------


def slice_orthophotos(chips_dir: Path) -> dict:
    """Tile every orthophoto; return {chip_name: per-class pixel counts}."""
    img_paths = sorted((RAW_DIR / "images").glob("*.tif"))
    mask_paths = sorted((RAW_DIR / "masks").glob("*.tif"))
    if not img_paths:
        raise FileNotFoundError(f"No .tif files found in {RAW_DIR / 'images'}")
    if len(img_paths) != len(mask_paths):
        raise RuntimeError(f"{len(img_paths)} images but {len(mask_paths)} masks")

    chip_stats = {}
    for img_path, mask_path in tqdm(list(zip(img_paths, mask_paths)), desc="Orthophotos"):
        if img_path.stem != mask_path.stem:
            raise RuntimeError(f"Name mismatch: {img_path.name} vs {mask_path.name}")

        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            print(f"  [skip] could not read {img_path.name} (corrupted?)")
            continue
        if img.shape[:2] != mask.shape:
            print(f"  [skip] size mismatch in {img_path.name}")
            continue
        bad = np.setdiff1d(np.unique(mask), list(CLASS_NAMES))
        if bad.size:
            raise ValueError(f"{mask_path.name} has unexpected labels {bad}")

        # Same loop as the official split.py: k counts EVERY grid position,
        # including incomplete edge tiles that are discarded.
        k = 0
        h, w = mask.shape
        for y in range(0, h, TILE_SIZE):
            for x in range(0, w, TILE_SIZE):
                img_tile = img[y:y + TILE_SIZE, x:x + TILE_SIZE]
                mask_tile = mask[y:y + TILE_SIZE, x:x + TILE_SIZE]
                if img_tile.shape[:2] == (TILE_SIZE, TILE_SIZE):
                    name = f"{img_path.stem}_{k}"
                    img_out = chips_dir / f"{name}.jpg"
                    mask_out = chips_dir / f"{name}_m.png"
                    if OVERWRITE or not (img_out.exists() and mask_out.exists()):
                        cv2.imwrite(str(img_out), img_tile,
                                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                        cv2.imwrite(str(mask_out), mask_tile)
                    chip_stats[name] = np.bincount(mask_tile.ravel(), minlength=5).tolist()
                k += 1
    return chip_stats


def write_splits(chip_stats: dict) -> dict:
    """Copy official split lists, keeping only chips that exist."""
    split_summary = {}
    for split in ("train", "val", "test"):
        src = RAW_DIR / f"{split}.txt"
        if not src.exists():
            raise FileNotFoundError(f"Official split file missing: {src}")
        names = [n.strip() for n in src.read_text().splitlines() if n.strip()]
        kept = [n for n in names if n in chip_stats]
        missing = len(names) - len(kept)
        (OUT_DIR / f"{split}.txt").write_text("\n".join(kept) + "\n")

        if missing:
            print(f"  [warn] {split}: {missing} listed chips not found (skipped)")
        if not kept:
            raise RuntimeError(f"No chips from {split}.txt exist - check RAW_DIR")

        counts = np.sum([chip_stats[n] for n in kept], axis=0)
        total = int(counts.sum())
        manmade = int(sum(counts[c] for c in MANMADE_CLASSES))
        split_summary[split] = {
            "chips": len(kept),
            "missing_from_list": missing,
            "class_pixel_fraction": {CLASS_NAMES[c]: round(counts[c] / total, 4)
                                     for c in range(5)},
            "manmade_fraction": round(manmade / total, 4),
        }
    return split_summary


def main():
    chips_dir = OUT_DIR / "chips"
    chips_dir.mkdir(parents=True, exist_ok=True)

    chip_stats = slice_orthophotos(chips_dir)
    print(f"\nChips available: {len(chip_stats)}")

    summary = write_splits(chip_stats)
    (OUT_DIR / "stats.json").write_text(json.dumps(summary, indent=2))

    print("\nSplit summary")
    print(f"{'split':<6} {'chips':>6} {'missing':>8} {'manmade %':>10}")
    for split, s in summary.items():
        print(f"{split:<6} {s['chips']:>6} {s['missing_from_list']:>8} "
              f"{100 * s['manmade_fraction']:>9.2f}%")
    print(f"\nFull class breakdown saved to {OUT_DIR / 'stats.json'}")


if __name__ == "__main__":
    main()