
# CSC173 Deep Computer Vision Project Proposal
**Student:** Yusuf Ali M. Macalangan, 2022-0138  
**Date:** December 04, 2026

## 1. Project Title 
Manmade vs. Natural Structure Detector using Aerial Semantic Segmentation

## 2. Problem Statement
Manually mapping built-up areas versus natural terrain from aerial imagery is slow, expensive, and prone to human error. In the Philippines, accurately separating manmade infrastructure from natural landscapes is essential for urban planning, flood-risk assessment, and disaster response. This project addresses this problem by training a deep learning semantic segmentation model to automatically classify aerial images at the pixel level into manmade and natural regions.

## 3. Objectives
- Train a binary semantic segmentation model to separate Manmade and Natural structures, targeting a validation IoU $\ge 0.80$ and F1 (Dice) Score $\ge 0.88$.
- Build a complete PyTorch pipeline covering tile preprocessing, binary class remapping, data augmentation, training, and evaluation.
- Create an inference script that overlays color-coded predictions (red for manmade, green for natural) onto unseen aerial images.

## 4. Dataset Plan
- Source: LandCover.ai - 41 high-resolution aerial tiles ($25\text{--}50\text{ cm/pixel}$) sliced into 10,674 chips of $512 \times 512$ pixels.
- Classes: Remap the 5 original classes into 2 binary classes:
    - Manmade (1): Building + Road
    - Natural / Non-Manmade (0): Woodland + Water + Background
- Acquisition: Download the public dataset directly, slice the raw tiles into $512 \times 512$ chips, and split them into train, validation, and test sets.

## 5. Technical Approach
- Architecture sketch
  ```
  Aerial Image (512x512x3) --> Pretrained Encoder (MobileNetV2 / ResNet-34)
                                      │ (Skip Connections)
                                      V
  Binary Mask (512x512x1)  <-- U-Net Decoder + Sigmoid
  ```
- Model: U-Net with an ImageNet-pretrained MobileNetV2 (or ResNet-34) encoder via `segmentation-models-pytorch`.
- Framework: PyTorch, `segmentation-models-pytorch`, `albumentations`, OpenCV, and Matplotlib.
- Hardware: Local NVIDIA GPU Mobile RTX 4060 (6GB VRAM) or Google Colab T4 using Automatic Mixed Precision (`AMP`).

## 6. Expected Challenges & Mitigations
- Challenge: GPU Memory Limits when training on $512 \times 512$ images.
- Solution: Use a lightweight encoder (`MobileNetV2`), small batch sizes (4–8), and mixed precision (`AMP`).
- Challenge: Visual Variability (shadows, lighting, roof types).
- Solution: Apply `albumentations` (flips, $90^\circ$ rotations, brightness/contrast jitter) and pretrained weights.