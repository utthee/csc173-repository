"""
dataset.py - LandCover.ai Dataset with on-the-fly binary remapping.

    Manmade (1) = Building (1) + Road (4)
    Natural (0) = Background (0) + Woodland (2) + Water (3)
"""

import json
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset
from tqdm import tqdm

# ----------------------------- CONFIG ---------------------------------
DATA_DIR = Path("data/processed")       # output of prepare_data.py
IMG_SIZE = 512
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Lookup table: original label -> binary label. Edit here to change classes.
REMAP = np.array([0, 1, 0, 0, 1], dtype=np.uint8)   # bg, building, wood, water, road
# ----------------------------------------------------------------------


def get_train_transforms():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=15,
                             val_shift_limit=10, p=0.3),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_eval_transforms():
    return A.Compose([
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def read_split(split: str, data_dir: Path = DATA_DIR) -> list:
    path = data_dir / f"{split}.txt"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run prepare_data.py first")
    return [n.strip() for n in path.read_text().splitlines() if n.strip()]


class LandCoverBinary(Dataset):
    """Returns (image [3,H,W] float, mask [1,H,W] float in {0,1}, name)."""

    def __init__(self, split: str, transform=None, data_dir: Path = DATA_DIR):
        self.data_dir = Path(data_dir)
        self.chips_dir = self.data_dir / "chips"
        self.split = split
        self.names = read_split(split, self.data_dir)
        self.transform = transform

    def __len__(self):
        return len(self.names)

    def load_raw(self, idx: int):
        name = self.names[idx]
        img = cv2.imread(str(self.chips_dir / f"{name}.jpg"), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(self.chips_dir / f"{name}_m.png"), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            raise FileNotFoundError(f"Missing or unreadable chip: {name}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img, REMAP[mask], name

    def __getitem__(self, idx: int):
        img, mask, name = self.load_raw(idx)
        if self.transform is not None:
            out = self.transform(image=img, mask=mask)
            img, mask = out["image"], out["mask"]
        else:
            img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
            mask = torch.from_numpy(mask)
        mask = mask.unsqueeze(0).float()
        return img, mask, name

    def manmade_fractions(self) -> np.ndarray:
        """Fraction of manmade pixels per chip (cached to JSON after first run)."""
        cache = self.data_dir / f"{self.split}_manmade.json"
        if cache.exists():
            data = json.loads(cache.read_text())
            if len(data) == len(self.names):
                return np.array([data[n] for n in self.names])
        data = {}
        for name in tqdm(self.names, desc=f"Scanning {self.split} masks"):
            m = cv2.imread(str(self.chips_dir / f"{name}_m.png"), cv2.IMREAD_GRAYSCALE)
            data[name] = float(REMAP[m].mean())
        cache.write_text(json.dumps(data))
        return np.array([data[n] for n in self.names])


def make_sample_weights(fractions: np.ndarray, boost: float = 3.0) -> np.ndarray:
    """Chips containing any manmade pixels are drawn `boost` times more often."""
    return np.where(fractions > 0, boost, 1.0)


def denormalize(img_tensor: torch.Tensor) -> np.ndarray:
    """[3,H,W] normalized tensor -> HxWx3 uint8 RGB."""
    img = img_tensor.cpu().numpy().transpose(1, 2, 0)
    img = img * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def _sanity_check():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for split in ("train", "val", "test"):
        ds = LandCoverBinary(split)
        print(f"{split:<5}: {len(ds)} chips")

    train = LandCoverBinary("train", transform=get_train_transforms())
    fr = train.manmade_fractions()
    print(f"\nTrain chips containing manmade pixels: {(fr > 0).sum()} / {len(fr)} "
          f"({100 * (fr > 0).mean():.1f}%)")
    print(f"Mean manmade fraction per chip: {100 * fr.mean():.2f}%")

    img, mask, name = train[int(np.argmax(fr))]
    print(f"\nSample '{name}': image {tuple(img.shape)} {img.dtype}, "
          f"mask {tuple(mask.shape)} values {torch.unique(mask).tolist()}")

    # Preview: 4 chips with the most manmade pixels, image + mask
    idxs = np.argsort(fr)[-4:]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for col, i in enumerate(idxs):
        im, m, n = train[int(i)]
        axes[0, col].imshow(denormalize(im))
        axes[0, col].set_title(n, fontsize=8)
        axes[1, col].imshow(m[0].numpy(), cmap="Reds", vmin=0, vmax=1)
        axes[1, col].set_title(f"manmade {100 * fr[i]:.1f}%", fontsize=8)
        for ax in axes[:, col]:
            ax.axis("off")
    out = Path("outputs/plots/dataset_preview.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=100)
    print(f"Preview saved to {out}")


if __name__ == "__main__":
    _sanity_check()