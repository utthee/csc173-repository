
"""review_labels.py - Check corrected Philippine labels."""

import argparse
from pathlib import Path

import cv2
import numpy as np

# ----------------------------- CONFIG ---------------------------------
PH_DIR = Path("data/ph")
DONE_DIR = PH_DIR / "labels_done"
OUT_PATH = Path("outputs/plots/label_review.jpg")
THUMB = 384
# ----------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    done = sorted(DONE_DIR.glob("*_m.png"), key=lambda p: p.stat().st_mtime)
    if not done:
        print(f"No masks in {DONE_DIR} yet.")
        return

    for split in ("train", "test"):
        lst = PH_DIR / f"{split}.txt"
        names = [n.strip() for n in lst.read_text().splitlines() if n.strip()] if lst.exists() else []
        n_done = sum((DONE_DIR / f"{n}_m.png").exists() for n in names)
        print(f"{split:<5}: {n_done} / {len(names)} labeled")

    rows, problems = [], 0
    for p in (done if args.all else done[-6:]):
        name = p.name[:-len("_m.png")]
        chip = cv2.imread(str(PH_DIR / "chips" / f"{name}.jpg"))
        mask = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if chip is None:
            print(f"  [problem] {p.name}: no matching chip (file name changed?)")
            problems += 1
            continue
        if mask is None:
            print(f"  [problem] {p.name}: unreadable")
            problems += 1
            continue
        if mask.ndim == 3:
            if mask.shape[2] == 4 and mask[..., 3].min() == 0 and mask[..., :3].max() == 0:
                print(f"  [problem] {p.name}: transparent/empty - was the mask layer hidden?")
                problems += 1
                continue
            mask = cv2.cvtColor(mask[..., :3], cv2.COLOR_BGR2GRAY)
        if mask.shape != chip.shape[:2]:
            print(f"  [problem] {p.name}: size {mask.shape[::-1]} != chip {chip.shape[1::-1]}")
            problems += 1
            continue
        binary = mask > 127
        gray_frac = ((mask > 30) & (mask < 225)).mean()
        if gray_frac > 0.05:
            print(f"  [check] {p.name}: {100 * gray_frac:.0f}% gray pixels - "
                  f"is the photo layer still visible in the export?")
        overlay = chip.copy()
        overlay[binary] = (0.45 * overlay[binary] + 0.55 * np.array([40, 40, 230])).astype(np.uint8)
        pair = np.hstack([cv2.resize(chip, (THUMB, THUMB)), cv2.resize(overlay, (THUMB, THUMB))])
        cv2.putText(pair, f"{name}  manmade {100 * binary.mean():.1f}%", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        rows.append(pair)

    if rows:
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(OUT_PATH), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"\nReview sheet ({len(rows)} chips) saved to {OUT_PATH}")
    print("All masks OK." if not problems else f"{problems} problem(s) found - fix those files.")


if __name__ == "__main__":
    main()