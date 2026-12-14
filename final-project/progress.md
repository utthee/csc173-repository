# CSC173 Deep Computer Vision Project Progress Report
**Student:** Yusuf Ali M. Macalangan, 2022-0138  
**Date:** December 14, 2026  
**Repository:** [https://github.com/utthee/Manmade-vs.-Natural-Structure-Detection-in-Aerial-Imagery-Using-Semantic-Segmentation](https://github.com/utthee/Manmade-vs.-Natural-Structure-Detection-in-Aerial-Imagery-Using-Semantic-Segmentation)  


## 📊 Current Status
| Milestone | Status | Notes |
|-----------|--------|-------|
| Dataset Preparation | ✅ Completed | 10,674 chips (512×512) from LandCover.ai |
| Initial Training | ✅ Completed | 30 / 30 epochs |
| Baseline Evaluation | ✅ Completed | Test mean IoU 0.853 |
| Model Fine-tuning | ✅ Completed | 44 hand-labeled Philippine tiles; manmade IoU 0.434 → 0.673 |

## 1. Dataset Progress
- **Total images:** 10,674 chips of 512×512 px (from 41 aerial photos of Poland)
- **Train/Val/Test split:** 7,470 / 1,602 / 1,602 (70% / 15% / 15%, official split)
- **Classes implemented:** 2 classes: Manmade (buildings + roads) and Natural (woodland, water, fields)
- **Preprocessing applied:** 512×512 tiling, ImageNet normalization, augmentation (flips, 90° rotations, brightness/contrast)
- **Philippine data:** 44 tiles from Google Earth screenshots of 12 locations, resized to ~0.3 m/pixel and hand-labeled (26 train tiles from 8 locations, 18 test tiles from 4 other locations)

**Sample data preview:**
![Dataset Sample](images/dataset_preview.png)

## 2. Training Progress

**Setup:** U-Net with a pretrained ResNet-34 encoder, BCE + Dice loss, AdamW, batch size 8, mixed precision.

**Training Curves**
![Training Curves](images/training_curves.png)

**Base model metrics (best epoch):**
| Metric | Train | Val |
|--------|-------|-----|
| Loss | 0.115 | 0.119 |
| Mean IoU | — | 0.855 |
| F1 (manmade) | — | 0.836 |
| Precision | — | 0.850 |
| Recall | — | 0.822 |

**Test set:** mean IoU **0.853** (target ≥ 0.80 ✅), mean F1 **0.915** (target ≥ 0.88 ✅).

**Fine-tuning on Philippine imagery** (10 epochs, low learning rate, 30% Philippine / 70% LandCover.ai tiles per batch):
| Test set | Manmade IoU before | Manmade IoU after |
|----------|--------------------|-------------------|
| Philippine (average of 4 new locations) | 0.434 | **0.673** |
| LandCover.ai | 0.709 | 0.690 |

![Before vs after fine-tuning](images/finetune_comparison.png)

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| Class imbalance (only 2.5% of pixels are manmade) | ✅ Fixed | BCE + Dice loss, oversampled chips with manmade pixels |
| GPU memory (8 GB laptop GPU) | ✅ Fixed | Mixed precision, batch size 8 (uses 3.7 GB) |
| Laptop overheating | ✅ Fixed | Closed background apps; training can resume from checkpoints |
| Model trained on Poland, weak on Philippine scenes | ✅ Fixed | Fine-tuned on hand-labeled Philippine tiles; every test location improved |
| Screenshots at different zoom levels | ✅ Fixed | Resized each screenshot to ~0.3 m/pixel to match the training data |
| Slow manual labeling | ✅ Fixed | Model drafts the masks; a custom paint tool is used to correct them |

## 4. Next Steps (Before Final Submission)
- [x] Finish labeling Philippine images
- [x] Fine-tune the model and compare before vs. after
- [x] Complete README.md with final results
- [X] Record 5-min demo video
- [X] Final presentation slides