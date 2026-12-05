# Surgical Tool Detection and Remaining-Time Prediction (Cholec80)

**Collaborators:** Nishant Naravarajula, Ayushi Baidya

## Questions
1. **Tool detection (multi-label classification):** which of 7 surgical tools are visible in each video frame?
2. **Remaining time (regression):** how many minutes of surgery are left, given the tool history so far?
3. **Label efficiency:** how many labeled surgeries are needed before performance levels off?

## Dataset
[Cholec80](http://camma.u-strasbg.fr/datasets): 80 laparoscopic gallbladder-removal videos (13 surgeons, 25 fps), with tool presence labeled once per second for 7 tools: Grasper, Bipolar, Hook, Scissors, Clipper, Irrigator, SpecimenBag. That's 184,498 labeled frames.

- **Train / validation:** videos 1–40, tuned with 5-fold cross-validation **grouped by video**
- **Test:** videos 41–80, used only for final results
- Splits are always by video, never by frame, because neighboring frames are near-duplicates.

The dataset is not included in this repo (license: CC BY-NC-SA 4.0). Request it from the CAMMA lab and unzip it into `data/`.

## Setup
Requires Python 3.11. An NVIDIA GPU is recommended for the CNN and embedding steps.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # skip --index-url on Mac
pip install -r requirements.txt
```

## Project structure
```
data/                      # not in git
├── videos/                # videoXX.mp4 (from Cholec80)
├── tool_annotations/      # videoXX-tool.txt (from Cholec80)
├── frames/videoXX/        # 1 fps, 224×224 JPGs      ← extract_frames.py
├── labels.csv             # all labels in one table   ← labels.py
└── features/
    ├── resnet18.npy       # (184498, 512)             ← extract_embeddings.py
    └── hog_color.npy      # (184498, 6180)            ← extract_hog.py
splits/folds.csv           # video → CV fold (committed so everyone uses the same folds)
src/
├── labels.py
├── extract_frames.py
├── splits.py
├── extract_embeddings.py
├── extract_hog.py
└── evaluate.py
```

## Pipeline
Run from the project root, in this order:

| Step | Command | Output |
|---|---|---|
| 1. Merge labels | `python src/labels.py` | `data/labels.csv` (184,498 rows) |
| 2. Extract frames | `python src/extract_frames.py` (or `... 1 2 41 42` for a subset) | `data/frames/` (~3.8 GB) |
| 3. CV folds | `python src/splits.py` | `splits/folds.csv` (5 folds × 8 videos) |
| 4. ResNet-18 embeddings | `python src/extract_embeddings.py` | `data/features/resnet18.npy` |
| 5. HOG + color features | `python src/extract_hog.py` | `data/features/hog_color.npy` |
| 6. Evaluation self-test | `python src/evaluate.py` | sanity checks for the scorer |

**Row order rule:** row *i* of every feature file is row *i* of `labels.csv`.

**No videos?** Only steps 1–2 need the raw videos. Teammates can use a shared zip of `data/frames/` and `data/labels.csv` instead (~3.8 GB).

## Features
| Feature set | Dimensions | Description |
|---|---|---|
| ResNet-18 embedding | 512 | ImageNet-pretrained ResNet-18, final layer removed |
| HOG + color histogram | 6,180 | HOG (9 orientations, 16-px cells, 2×2 blocks) on grayscale + 32-bin HSV histogram per channel |

## Evaluation
All tool-detection models are scored with `src/evaluate.py`:
- **Per-tool average precision (AP)** and **mean AP (mAP)**, the headline metric
- **F1**, with a per-tool threshold chosen on validation folds, never on test
- Optional smoothing over neighboring seconds; `causal=True` for remaining-time features (no future frames)

Reference floor: random predictions score mAP = 0.174 on the test set.

## Models
| Task | Models | Status |
|---|---|---|
| Tool detection | Logistic regression, SVM, random forest | in progress |
| Tool detection | Fine-tuned ResNet-18 (`feat/cnn-multilabel`) | in progress |
| Remaining time | Baseline (mean duration − elapsed), polynomial ridge regression, random forest, GRU | planned |
| Label efficiency | Best models trained on 2, 5, 10, 20, 40 videos | planned |

## References
1. Twinanda et al., "EndoNet: A Deep Architecture for Recognition Tasks on Laparoscopic Videos," IEEE TMI, 2017.
2. Wang et al., "Efficient Surgical Tool Recognition via HMM-Stabilized Deep Learning," arXiv:2404.04992, 2024.
3. Khan et al., "Surgical Scene Understanding in the Era of Foundation AI Models: A Comprehensive Review," arXiv:2502.14886, 2025.

About the content:
- It describes only what's actually in main now. The Models table marks the rest "in progress" or "planned", and you update it as you go.
- Your evaluate.py PR may not be merged yet. If not, merge it first so the README's file list is true.
- Ayushi's CNN is listed under her branch name. Once she merges, add her files to the structure.