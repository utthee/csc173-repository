
"""demo.py - Interactive web demo for the Manmade vs Natural segmentation model."""

import sys
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch

from predict import (CHECKPOINT, IMG_EXTS, default_threshold, load_model,
                     make_overlay, predict_large)

# ----------------------------- CONFIG ---------------------------------
EXAMPLE_DIRS = [Path("samples_ph"), Path("samples_demo")]   # optional folders
FINETUNED_CKPT = Path("outputs/finetune/finetuned_ph.pth")
MAX_SIDE = 4000          # larger uploads are downscaled to keep the demo fast
# ----------------------------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_BASE = "--base" in sys.argv          # python demo.py --base  -> LandCover.ai-only model
CKPT = CHECKPOINT if USE_BASE or not FINETUNED_CKPT.exists() else FINETUNED_CKPT
MODEL_NAME = ("base model (LandCover.ai)" if CKPT == CHECKPOINT
              else "fine-tuned on Philippine imagery")
MODEL = load_model(DEVICE, CKPT)
DEFAULT_T = default_threshold()


def warm_up():
    predict_large(MODEL, np.zeros((512, 512, 3), np.uint8), DEVICE, tta=False)


def prob_heatmap(prob):
    heat = cv2.applyColorMap((prob * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)


def render(img, prob, threshold):
    mask = prob > threshold
    overlay = make_overlay(img, mask)
    mask_img = (mask.astype(np.uint8) * 255)
    pct = 100 * mask.mean()
    stats = (f"**Manmade:** {pct:.2f}% of the image  |  "
             f"**Natural:** {100 - pct:.2f}%  |  threshold {threshold:.2f}")
    return overlay, mask_img, stats


def detect(img, threshold, use_tta, scale):
    if img is None:
        raise gr.Error("Upload an image first.")
    img = np.ascontiguousarray(img[..., :3])
    h, w = img.shape[:2]
    if max(h, w) > MAX_SIDE:
        f = MAX_SIDE / max(h, w)
        img = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]

    t0 = time.time()
    work = img if scale == 1.0 else cv2.resize(img, None, fx=scale, fy=scale,
                                               interpolation=cv2.INTER_AREA)
    prob = predict_large(MODEL, work, DEVICE, tta=use_tta)
    if scale != 1.0:
        prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
    elapsed = time.time() - t0

    overlay, mask_img, stats = render(img, prob, threshold)
    stats += f"  |  {w}x{h} px in {elapsed:.1f}s on {DEVICE.type.upper()}"
    return overlay, mask_img, prob_heatmap(prob), stats, (img, prob)


def rethreshold(threshold, cache):
    if cache is None:
        return gr.update(), gr.update(), gr.update()
    img, prob = cache
    return render(img, prob, threshold)


def find_examples():
    files = []
    for d in EXAMPLE_DIRS:
        if d.is_dir():
            files += sorted(str(p) for p in d.iterdir() if p.suffix.lower() in IMG_EXTS)
    return files[:12]


def build_ui():
    with gr.Blocks(title="Manmade vs Natural Detector") as ui:
        gr.Markdown(
            "# Manmade vs Natural Structure Detection\n"
            f"U-Net (ResNet-34), {MODEL_NAME} · "
            "<span style='color:#e61e1e'>■ Red = Manmade</span> (buildings, roads) · "
            "<span style='color:#1eb43c'>■ Green = Natural</span> (woodland, water, fields)")
        cache = gr.State(None)
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Image(label="Aerial image", type="numpy", height=380)
                threshold = gr.Slider(0.05, 0.95, value=DEFAULT_T, step=0.05,
                                      label="Decision threshold (updates instantly)")
                use_tta = gr.Checkbox(value=True, label="Test-time augmentation (flips)")
                scale = gr.Slider(0.25, 1.0, value=1.0, step=0.05,
                                  label="Input scale (lower for very sharp / zoomed-in imagery)")
                btn = gr.Button("Detect", variant="primary")
            with gr.Column(scale=2):
                overlay = gr.Image(label="Overlay", height=460)
                stats = gr.Markdown()
                with gr.Row():
                    mask = gr.Image(label="Binary mask (white = manmade)", height=260)
                    heat = gr.Image(label="Model confidence (bright = manmade)", height=260)

        examples = find_examples()
        if examples:
            gr.Examples(examples=examples, inputs=inp, label="Example images")

        btn.click(detect, [inp, threshold, use_tta, scale],
                  [overlay, mask, heat, stats, cache])
        threshold.release(rethreshold, [threshold, cache], [overlay, mask, stats])
    return ui


if __name__ == "__main__":
    print(f"Loaded {CKPT} ({MODEL_NAME}) on {DEVICE} ... warming up")
    warm_up()
    build_ui().launch(inbrowser=True)