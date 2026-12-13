# CSC173 Deep Computer Vision Project Progress Report
**Student:** Yusuf Ali M. Macalangan, 2022-0138  
**Date:** December 13, 2026  
**Repository:** [https://github.com/utthee/Manmade-vs.-Natural-Structure-Detection-in-Aerial-Imagery-Using-Semantic-Segmentation](https://github.com/utthee/Manmade-vs.-Natural-Structure-Detection-in-Aerial-Imagery-Using-Semantic-Segmentation)  


## 📊 Current Status
| Milestone | Status | Notes |
|-----------|--------|-------|
| Dataset Preparation | ✅ Completed | 10,674 chips (512x512) from LandCover.ai |
| Initial Training | ✅ Completed | 30 / 30 epochs |
| Baseline Evaluation | ✅ Completed | Test mean IoU 0.853 |
| Model Fine-tuning | ⏳ In Progress | Labeling Philippine images |

## 1. Dataset Progress
- **Total images:** 10,674 chips of 512x512 px (from 41 aerial photos of Poland)
- **Train/Val/Test split:** 7,470 / 1,602 / 1,602 (70% / 15% / 15%, official split)
- **Classes implemented:** 2 classes: Manmade (buildings + roads) and Natural (woodland, water, fields)
- **Preprocessing applied:** 512x512 tiling, ImageNet normalization, augmentation (flips, 90° rotations, brightness/contrast)

**Sample data preview:**
![Dataset Sample](images/dataset_preview.png)
 
## 2. Training Progress
 
**Setup:** U-Net with a pretrained ResNet-34 encoder, BCE + Dice loss, AdamW, batch size 8, mixed precision.
 
**Training Curves**
![Training Curves](images/training_curves.png)

**Setup:** U-Net with a pretrained ResNet-34 encoder, BCE + Dice loss, AdamW, batch size 8, mixed precision.

**Current Metrics (best epoch):**
| Metric | Train | Val |
|--------|-------|-----|
| Loss | 0.115 | 0.119 |
| Mean IoU | - | 0.855 |
| F1 (manmade) | - | 0.836 |
| Precision | - | 0.850 |
| Recall | - | 0.822 |

**Test set:** mean IoU **0.853** (target ≥ 0.80 ✅), mean F1 **0.915** (target ≥ 0.88 ✅).

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| Class imbalance (only 2.5% of pixels are manmade) | ✅ Fixed | BCE + Dice loss, oversampled chips with manmade pixels |
| GPU memory (8 GB laptop GPU) | ✅ Fixed | Mixed precision, batch size 8 (uses 3.7 GB) |
| Laptop overheating | ✅ Fixed | Closed background apps; training can resume from checkpoints |
| Dirt roads often missed (79% road recall) | ⏳ Ongoing | Fine-tuning on Philippine images |
| Model trained on Poland, weaker on Philippine scenes | ⏳ Ongoing | Labeling 44 Philippine image tiles for fine-tuning |

## 4. Next Steps (Before Final Submission)
- [ ] Finish labeling Philippine images
- [ ] Fine-tune the model and compare before vs. after
- [ ] Record 5-min demo video
- [ ] Complete README.md with final results