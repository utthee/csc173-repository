# Manmade vs. Natural Structure Detection in Aerial Imagery Using Semantic Segmentation

A U-Net (ResNet-34 encoder) that labels every pixel of an aerial image as **Manmade** (buildings, roads) or **Natural** (woodland, water, fields). Trained on the [LandCover.ai](https://landcover.ai.linuxpolska.com/) dataset.

**Video presentation:** [Video presentation](https://youtu.be/hWovuq6Eiv0)

**Github Pages:** [Github Pages](https://utthee.github.io/csc173-repository/final-project/) 

**Slides:** [presentation/slides.pdf](presentation/slides.pdf)

## Final Results

Two models: the **base model** trained on LandCover.ai (Poland), and the **fine-tuned model** adapted to the Philippines with 26 hand-labeled tiles.

| Model | LandCover.ai test: mean IoU | LandCover.ai test: manmade IoU | Philippine test: mean IoU | Philippine test: manmade IoU |
|---|---|---|---|---|
| Base model | 0.850 | 0.709 | 0.613 | 0.434 |
| **Fine-tuned model** | 0.840 | 0.690 | **0.764** | **0.673** |

*Threshold 0.45, no test-time augmentation. Philippine scores are averaged over the 4 test locations.*

**Takeaways**
- The base model meets both proposal targets on LandCover.ai (mean IoU 0.853 ≥ 0.80 and mean F1 0.915 ≥ 0.88, with test-time augmentation).
- Fine-tuning on Philippine imagery raised manmade IoU on new Philippine locations from 0.434 to 0.673 (+55%), while LandCover.ai performance dropped by only 0.01–0.02.
- Buildings are easier than roads: the base model finds 88% of building pixels but 79% of road pixels. Unpaved and tree-covered roads cause most errors.

![Before vs after fine-tuning](images/finetune_comparison.png)

## Base model (LandCover.ai)

Test set: 1,602 chips of 512×512 px, with test-time augmentation.

| Metric | Score | Target |
|---|---|---|
| Mean IoU | **0.853** | ≥ 0.80 ✅ |
| Mean F1 | **0.915** | ≥ 0.88 ✅ |
| Manmade IoU | 0.716 | |
| Precision / Recall (manmade) | 0.849 / 0.821 | |

Buildings are detected well (88% recall). Roads are harder (79%), especially dirt roads and roads under trees.

## Fine-tuning on Philippine imagery

The model above was trained only on aerial photos of Poland. To adapt it to Philippine scenes, we labeled 44 tiles (512×512) from Google Earth screenshots of 12 locations, each screenshot resized (factor 0.39–0.75) to about 0.3 m/pixel to match the training resolution: 26 tiles from 8 locations for training and 18 tiles from 4 *different* locations for testing (Manila, rice paddies, a mountain dirt road and a coastal village). We then fine-tuned for 10 short epochs with a low learning rate, mixing Philippine tiles (30%) with LandCover.ai tiles (70%).

| Test set | Manmade IoU before | Manmade IoU after |
|---|---|---|
| Philippine (18 tiles, all pixels) | 0.478 | **0.878** |
| Philippine (average of the 4 locations) | 0.434 | **0.673** |
| LandCover.ai (1,602 tiles) | 0.709 | 0.690 |

| Philippine test location | Before | After |
|---|---|---|
| Manila (dense city) | 0.476 | 0.899 |
| Rice paddies | 0.565 | 0.647 |
| Mountain dirt road | 0.469 | 0.595 |
| Coastal village | 0.227 | 0.552 |

Every test location improved. The original model was very cautious on Philippine scenes (precision 0.99, recall 0.48); after fine-tuning, precision and recall are balanced (0.93 / 0.94) and it now finds dirt roads and small houses it used to miss. Performance on LandCover.ai dropped only slightly (−0.02 IoU).

**Caveats:** the Philippine test set is small (18 tiles from 4 locations), so these numbers are indicative. The all-pixels score is dominated by the dense Manila tiles, so the location average is the fairer summary. The labels were made by correcting the original model's drafts, which, if anything, favors the *original* model, so the improvement is likely conservative.

## Setup

```bash
cd final-project
python -m venv .venv
source .venv/Scripts/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Download [landcover.ai.v1.zip](https://landcover.ai.linuxpolska.com/download/landcover.ai.v1.zip) and extract it into `data/raw/`. Run all commands from this folder.

## Usage

```bash
python src/prepare_data.py          # cut images into 512x512 chips
python src/train.py                 # train the model
python src/evaluate.py              # test-set results
python src/predict.py image.jpg     # predict on any image
python src/demo.py                  # web demo at http://127.0.0.1:7860
```

Philippine fine-tuning:

```bash
python src/prepare_ph.py            # screenshots -> 512x512 tiles + draft masks
python src/label_tool.py            # correct the masks
python src/finetune.py              # fine-tune and compare before vs after
```

## Folder structure

```
├── src/          # all Python scripts
├── images/       # figures
├── proposal.md   # project proposal
└── progress.md   # progress report
```

## References

- Boguszewski et al., "LandCover.ai: Dataset for Automatic Mapping of Buildings, Woodlands, Water and Roads from Aerial Imagery," CVPR Workshops, 2021.
- [segmentation-models-pytorch](https://github.com/qubvel-org/segmentation_models.pytorch)
- Philippine imagery: Google Earth, © Google (not redistributed).
