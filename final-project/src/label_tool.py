
""" label_tool.py - Paint-style labeling tool for the Philippine chips. """

import argparse
from pathlib import Path

import cv2
import numpy as np

# ----------------------------- CONFIG ---------------------------------
PH_DIR = Path("data/ph")
DONE_DIR = PH_DIR / "labels_done"
DISPLAY_SCALE = 1.5
OVERLAY_ALPHA = 0.45
MANMADE_BGR = (40, 40, 235)
BRUSH_MIN, BRUSH_MAX, BRUSH_START = 1, 60, 6     # radius in chip pixels
UNDO_LIMIT = 40
WINDOW = "Label tool - N: save+next | F: polygon | Z: undo | Q: quit"
# ----------------------------------------------------------------------


class Labeler:
    def __init__(self, names):
        self.names = names
        self.idx = 0
        self.brush = BRUSH_START
        self.poly_mode = False
        self.poly = []
        self.view = "overlay"          # overlay | photo | mask
        self.cursor = None
        self.painting = 0              # 0 none, 1 manmade, -1 natural
        self.last_pt = None
        self.quit = False
        self.load()

    # ---------- file handling ----------
    def paths(self, name):
        return (PH_DIR / "chips" / f"{name}.jpg",
                PH_DIR / "labels" / f"{name}_m.png",
                DONE_DIR / f"{name}_m.png")

    def is_done(self, name):
        return self.paths(name)[2].exists()

    @staticmethod
    def read_mask(path, shape):
        m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if m is None:
            return np.zeros(shape, bool)
        if m.ndim == 3:
            m = cv2.cvtColor(m[..., :3], cv2.COLOR_BGR2GRAY)
        return m > 127

    def load(self):
        name = self.names[self.idx]
        chip_p, draft_p, done_p = self.paths(name)
        self.chip = cv2.imread(str(chip_p))
        if self.chip is None:
            raise FileNotFoundError(f"Missing chip {chip_p}")
        shape = self.chip.shape[:2]
        self.draft = self.read_mask(draft_p, shape)
        self.mask = self.read_mask(done_p, shape) if done_p.exists() else self.draft.copy()
        self.undo_stack = []
        self.poly = []
        self.dirty = False

    def save(self):
        DONE_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(self.paths(self.names[self.idx])[2]),
                    self.mask.astype(np.uint8) * 255)

    def go(self, step, save=True):
        if save:
            self.save()
        self.idx = int(np.clip(self.idx + step, 0, len(self.names) - 1))
        self.load()

    # ---------- editing ----------
    def push_undo(self):
        self.undo_stack.append(self.mask.copy())
        if len(self.undo_stack) > UNDO_LIMIT:
            self.undo_stack.pop(0)
        self.dirty = True

    def to_chip(self, x, y):
        h, w = self.mask.shape
        return (int(np.clip(x / DISPLAY_SCALE, 0, w - 1)),
                int(np.clip(y / DISPLAY_SCALE, 0, h - 1)))

    def stroke(self, p0, p1, value):
        canvas = self.mask.astype(np.uint8)
        cv2.line(canvas, p0, p1, int(value), thickness=2 * self.brush, lineType=cv2.LINE_8)
        cv2.circle(canvas, p1, self.brush, int(value), -1)
        self.mask = canvas.astype(bool)

    def fill_poly(self, value):
        if len(self.poly) >= 3:
            self.push_undo()
            canvas = self.mask.astype(np.uint8)
            cv2.fillPoly(canvas, [np.array(self.poly, np.int32)], int(value))
            self.mask = canvas.astype(bool)
        self.poly = []

    def on_mouse(self, event, x, y, flags, _param=None):
        pt = self.to_chip(x, y)
        self.cursor = pt
        if event == cv2.EVENT_MOUSEWHEEL:
            step = 1 if cv2.getMouseWheelDelta(flags) > 0 else -1
            self.brush = int(np.clip(self.brush + step, BRUSH_MIN, BRUSH_MAX))
            return
        if self.poly_mode:
            if event == cv2.EVENT_LBUTTONDOWN:
                self.poly.append(pt)
            return
        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            self.push_undo()
            self.painting = 1 if event == cv2.EVENT_LBUTTONDOWN else -1
            self.last_pt = pt
            self.stroke(pt, pt, self.painting > 0)
        elif event == cv2.EVENT_MOUSEMOVE and self.painting:
            self.stroke(self.last_pt, pt, self.painting > 0)
            self.last_pt = pt
        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            self.painting = 0
            self.last_pt = None

    def on_key(self, key):
        if key < 0:
            return
        k = chr(key & 0xFF).lower() if (key & 0xFF) < 128 else ""
        if key in (13, 10):                       # Enter
            self.fill_poly(True)
        elif key == 27:                           # Esc
            self.poly = []
        elif k == "x" and self.poly_mode:
            self.fill_poly(False)
        elif k == "f":
            self.poly_mode = not self.poly_mode
            self.poly = []
        elif k == "[":
            self.brush = max(BRUSH_MIN, self.brush - 1)
        elif k == "]":
            self.brush = min(BRUSH_MAX, self.brush + 1)
        elif k == "z" and self.undo_stack:
            self.mask = self.undo_stack.pop()
        elif k == "h":
            self.view = "photo" if self.view != "photo" else "overlay"
        elif k == "m":
            self.view = "mask" if self.view != "mask" else "overlay"
        elif k == "c":
            self.push_undo()
            self.mask[:] = False
        elif k == "r":
            self.push_undo()
            self.mask = self.draft.copy()
        elif k in ("n", " "):
            if self.idx == len(self.names) - 1:
                self.save()
                print("Last chip saved - press Q to quit or P to go back.")
            else:
                self.go(+1)
        elif k == "p":
            self.go(-1)
        elif k == "k":
            self.go(+1, save=False)
        elif k == "q":
            self.save()
            self.quit = True

    # ---------- drawing ----------
    def render(self):
        if self.view == "mask":
            img = np.where(self.mask[..., None], 255, 0).astype(np.uint8).repeat(3, axis=2)
        else:
            img = self.chip.copy()
            if self.view == "overlay":
                color = np.zeros_like(img)
                color[:] = MANMADE_BGR
                blended = cv2.addWeighted(img, 1 - OVERLAY_ALPHA, color, OVERLAY_ALPHA, 0)
                img[self.mask] = blended[self.mask]
        disp = cv2.resize(img, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE,
                          interpolation=cv2.INTER_NEAREST)
        s = DISPLAY_SCALE
        if self.poly:
            pts = (np.array(self.poly) * s).astype(np.int32)
            cv2.polylines(disp, [pts], False, (0, 255, 255), 1, cv2.LINE_AA)
            for p in pts:
                cv2.circle(disp, tuple(int(v) for v in p), 3, (0, 255, 255), -1)
        if self.cursor is not None and not self.poly_mode:
            c = (int(self.cursor[0] * s), int(self.cursor[1] * s))
            cv2.circle(disp, c, max(1, int(self.brush * s)), (255, 255, 255), 1, cv2.LINE_AA)

        name = self.names[self.idx]
        n_done = sum(self.is_done(n) for n in self.names)
        status = (f"{self.idx + 1}/{len(self.names)}  {name}  "
                  f"[{'SAVED' if self.is_done(name) and not self.dirty else 'unsaved'}]  "
                  f"done {n_done}/{len(self.names)}  |  "
                  f"{'POLYGON (Enter=manmade, X=natural)' if self.poly_mode else f'BRUSH r={self.brush}'}"
                  f"  |  view: {self.view}")
        bar = np.full((30, disp.shape[1], 3), 32, np.uint8)
        cv2.putText(bar, status, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
        return np.vstack([bar, disp])


def load_names(split):
    names = []
    for s in (["test", "train"] if split == "all" else [split]):
        lst = PH_DIR / f"{s}.txt"
        if lst.exists():
            names += [n.strip() for n in lst.read_text().splitlines() if n.strip()]
    if not names:
        raise FileNotFoundError("No chips found - run prepare_ph.py first.")
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["all", "test", "train"], default="all")
    args = ap.parse_args()

    names = load_names(args.split)
    tool = Labeler(names)
    first_todo = next((i for i, n in enumerate(names) if not tool.is_done(n)), 0)
    if first_todo:
        tool.idx = first_todo
        tool.load()
    print(__doc__.split("CONTROLS")[1])

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, tool.on_mouse)
    while not tool.quit:
        cv2.imshow(WINDOW, tool.render())
        tool.on_key(cv2.waitKey(15))
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:   # window closed
            tool.save()
            break
    cv2.destroyAllWindows()
    done = sum(tool.is_done(n) for n in names)
    print(f"Saved. {done}/{len(names)} chips labeled -> {DONE_DIR}")


if __name__ == "__main__":
    main()