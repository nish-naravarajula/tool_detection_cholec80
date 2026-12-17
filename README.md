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
├── evaluate.py
├── train_classical.py     # LR, linear SVM, RF with grouped CV
├── train_rbf.py           # RBF SVM on a 10% frame sample
├── label_efficiency.py    # LR trained on 2–40 videos
├── make_figures.py        # summary table + charts
├── plot_hparams.py        # CV mAP across each hyperparameter grid
├── error_analysis.py      # where and why the best model fails
├── cnn_model.py, frame_dataset.py, image_transforms.py   # CNN building blocks
├── train_cnn.py, train_cnn_final.py, evaluate_cnn_test.py # CNN training + held-out test
└── remaining_time_baseline.py, remaining_time_regression.py, remaining_time_gru.py
tests/                     # unit tests for the CNN and GRU pipelines
results/                   # tables, logs, figures (score .npy files are gitignored)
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
| 7. Classical models | `python src/train_classical.py --model lr --features resnet18` (models: `lr`, `svm`, `rf`; features: `resnet18`, `hog_color`) | `results/{model}_{features}*` |
| 8. RBF SVM | `python src/train_rbf.py` | `results/rbf_resnet18*` |
| 9. Label efficiency | `python src/label_efficiency.py` | `results/label_efficiency*` |
| 10. Figures | `python src/make_figures.py` | `results/summary.csv`, `model_comparison.png`, `per_tool_ap.png` |
| 11. Error analysis | `python src/error_analysis.py` | `results/errors_grid.png` + tables |
| 12. Hyperparameter plot | `python src/plot_hparams.py` | `results/hparam_cv.png` |
| 12b. Error grid (4 hardest tools, used in the report) | `python src/errors_grid_hard.py` | `results/errors_grid_hard.png` |
| 13. Regressor sweep | `python src/remaining_time_sweep.py` | `results/remaining_time_sweep*.csv`, tuned-forest test result |

**Memory note:** linear SVM on HOG needs `--jobs 1` on a 16 GB machine (each parallel worker copies the 6,180-d data).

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

## Results: tool detection (test videos 41–80)
Test mAP after 5-second smoothing. Hyperparameters chosen by grouped 5-fold CV; thresholds chosen on out-of-fold predictions.

| Model | ResNet-18 | HOG + color |
|---|---|---|
| RBF SVM (trained on 10% of frames) | **0.617** | – |
| Linear SVM | 0.605 | 0.316 |
| Logistic regression | 0.591 | 0.324 |
| Random forest | 0.516 | 0.330 |
| Random guess | 0.174 | 0.174 |

The fine-tuned CNN (raw frames) reaches **0.808 raw test mAP**, against 0.542 raw for the RBF SVM; it was not smoothed, so compare raw with raw (details below).

![Model comparison](results/model_comparison.png)

**Hyperparameters:** CV mAP is flat near each optimum. On ResNet features LR stays within 0.014 of its best over C = 1e-4 to 1, which is smaller than the fold-to-fold spread. HOG needs strong regularisation (best C = 3e-5). The RBF SVM levels off from C = 10. Depth moves the forest by under 0.01.

![Hyperparameter CV curves](results/hparam_cv.png)

**Per-tool AP (best model):** Hook 0.95, SpecimenBag 0.86, Grasper 0.85, Bipolar 0.50, Clipper 0.48, Irrigator 0.43, Scissors 0.26.

![Per-tool AP](results/per_tool_ap.png)

### Key findings
- **The features matter more than the model.** Switching from HOG to ResNet features improves each classical model by 0.19–0.29 smoothed mAP (56–91% relative). The RBF SVM was run on ResNet features only.
- **A non-linear boundary helps.** The RBF SVM beats every linear model while using only 10% of the training frames.
- **Rare tools that look like other tools are hardest.** SpecimenBag is rare (6% of frames) but distinctive, so it scores well. Clipper and Scissors are rare *and* look like other thin metal shafts.
- **The model partly learns the stage of the surgery.** Clipper false alarms happen when Scissors is on screen 13× more often than usual, because clipping and cutting happen together. Irrigator ↔ SpecimenBag shows the same effect at the end of the surgery.
- **Difficulty varies by surgery.** Per-video mAP ranges from 0.49 to 0.82.

![Worst errors](results/errors_grid.png)

## Label efficiency
Logistic regression on ResNet features, trained on randomly chosen surgeries (3 random draws per size; 1 at 40, where all videos are used):

| Training videos | 2 | 5 | 10 | 20 | 40 |
|---|---|---|---|---|---|
| Test mAP | 0.39 | 0.46 | 0.50 | 0.55 | 0.59 |

![Label efficiency](results/label_efficiency.png)

The curve is still rising at 40 videos, so more labeled surgeries would help. Rare tools gain the most (Clipper 0.10 → 0.43).

## Status
| Part | Status |
|---|---|
| Data pipeline, features, evaluation | done |
| Classical models + RBF SVM, hyperparameter study | done |
| Label efficiency, error analysis | done |
| Fine-tuned CNN | done (Ayushi) |
| Remaining-time prediction (baseline, Ridge, polynomial Ridge, RF, GRU) | done (Ayushi) |

## Final CNN and Remaining-Time Results

**CNN:** Weighted, fine-tuned ResNet-18 trained for 2 epochs on 10,000 sampled frames across development surgeries 1-40. Best validation mAP: 0.8361. Held-out test on videos 41-80 (98,194 frames): **raw mAP 0.8081**, mean F1 0.6209. See `results/cnn_final_10000/`.

**CNN evaluation protocol:** Model configuration was selected using validation fold 0 (32 training surgeries and 8 validation surgeries), not five-fold CNN cross-validation. Final training sampled 10,000 frames from all 40 development surgeries. CNN F1 uses a fixed threshold of 0.5; validation-selected thresholds described elsewhere apply to the classical pipeline.

**Classical comparison:** RBF SVM raw test mAP 0.542; temporally smoothed test mAP 0.617. Compare the raw score with the CNN raw score.

**Remaining time:** GRU trained on causal sequences of raw RBF SVM tool scores and elapsed time, not CNN predictions. Held-out frame MAE: **12.1496 minutes**; per-surgery MAE: **10.4842 minutes**. Early/middle/late frame MAE: 18.10 / 13.15 / 5.18 minutes. See `results/remaining_time_gru_heldout.csv` and `results/remaining_time_gru_stages_heldout.csv`.

All regressors on the held-out surgeries with RBF SVM tool scores (frame MAE / per-surgery MAE, minutes): mean-duration baseline 13.85 / 11.76, Ridge 13.48 / 11.35, polynomial Ridge 14.72 / 12.67, random forest 13.04 / 11.44, GRU **12.15 / 10.48**.

**Regressor tuning** (5-fold CV, true labels, `src/remaining_time_sweep.py`): Ridge is insensitive to α (CV MAE 12.22–12.27 for α = 0.1–1000). Polynomial Ridge is worse at every α. Shallow forests generalise best: depth 2 gives 9.50 CV MAE vs 11.32 at depth 12. On the test surgeries the depth-2 forest gives 12.61 / 11.04, still behind the GRU. The GRU's hyperparameters were fixed.

The GRU fold scores are exploratory because upstream classifier training was not fully nested. Model checkpoints and raw prediction arrays are not tracked in Git.

## References
1. Twinanda et al., "EndoNet: A Deep Architecture for Recognition Tasks on Laparoscopic Videos," IEEE TMI, 2017.
2. Wang et al., "Efficient Surgical Tool Recognition via HMM-Stabilized Deep Learning," arXiv:2404.04992, 2024.
3. Khan et al., "Surgical Scene Understanding in the Era of Foundation AI Models: A Comprehensive Review," arXiv:2502.14886, 2025.