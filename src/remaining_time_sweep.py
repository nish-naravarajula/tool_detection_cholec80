"""Cross-validated hyperparameter sweep for the remaining-time regressors.

Uses the same 15 causal features (elapsed time, current tools, running tool
fractions), ground-truth tool labels, mean-duration baseline and 5 grouped
folds as remaining_time_regression.py, and varies one hyperparameter at a time.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

TOOLS = ["Grasper", "Bipolar", "Hook", "Scissors", "Clipper", "Irrigator", "SpecimenBag"]
ALPHAS = [0.1, 1, 10, 100, 1000]
DEPTHS = [1, 2, 3, 4, 6, 12, 20]


def build_features():
    labels = pd.read_csv("data/labels.csv").sort_values(["video", "second"]).reset_index(drop=True)
    durations = labels.groupby("video")["second"].max() + 1
    labels["elapsed_min"] = labels["second"] / 60
    labels["remaining_min"] = (labels["video"].map(durations) - labels["second"]) / 60
    counts = labels.groupby("video").cumcount() + 1
    for tool in TOOLS:
        labels[f"{tool}_history"] = labels.groupby("video")[tool].cumsum() / counts
    features = ["elapsed_min"] + TOOLS + [f"{t}_history" for t in TOOLS]
    return labels, features


def models():
    for a in ALPHAS:
        yield "ridge", "alpha", a, make_pipeline(StandardScaler(), Ridge(alpha=a))
    for a in ALPHAS:
        yield "poly_ridge", "alpha", a, make_pipeline(
            StandardScaler(), PolynomialFeatures(degree=2, include_bias=False), StandardScaler(), Ridge(alpha=a))
    for d in DEPTHS:
        yield "forest", "max_depth", d, RandomForestRegressor(
            n_estimators=50, max_depth=d, min_samples_leaf=10, random_state=42, n_jobs=-1)


def held_out_forest(depth):
    """Evaluate the CV-selected forest once on surgeries 41-80 with predicted RBF-SVM scores
    (trained on out-of-fold scores for surgeries 1-40), as in remaining_time_regression.py."""
    labels = pd.read_csv("data/labels.csv").sort_values(["video", "second"]).reset_index(drop=True)
    cols = [f"score_{t}" for t in TOOLS]
    for subset, path in [("train", "results/rbf_resnet18_oof.npy"), ("test", "results/rbf_resnet18_test_scores.npy")]:
        mask = labels["split"] == subset
        labels.loc[mask, cols] = np.load(path)
    durations = labels.groupby("video")["second"].max() + 1
    labels["elapsed_min"] = labels["second"] / 60
    labels["remaining_min"] = (labels["video"].map(durations) - labels["second"]) / 60
    counts = labels.groupby("video").cumcount() + 1
    for c in cols:
        labels[f"{c}_history"] = labels.groupby("video")[c].cumsum() / counts
    feats = ["elapsed_min"] + cols + [f"{c}_history" for c in cols]
    train, test = labels[labels.split == "train"], labels[labels.split == "test"]
    model = RandomForestRegressor(n_estimators=50, max_depth=depth, min_samples_leaf=10,
                                  random_state=42, n_jobs=-1).fit(train[feats], train["remaining_min"])
    err = np.abs(test["remaining_min"] - np.maximum(model.predict(test[feats]), 0))
    return {"model": "forest", "max_depth": depth, "frame_mae": err.mean(),
            "video_mae": err.groupby(test["video"]).mean().mean()}


if __name__ == "__main__":
    labels, features = build_features()
    folds = pd.read_csv("splits/folds.csv")
    rows = []
    for fold in range(5):
        train = labels[labels.video.isin(folds.loc[folds.fold != fold, "video"])]
        val = labels[labels.video.isin(folds.loc[folds.fold == fold, "video"])]
        for name, pname, value, model in models():
            model.fit(train[features], train["remaining_min"])
            err = np.abs(val["remaining_min"] - np.maximum(model.predict(val[features]), 0))
            rows.append({"model": name, "param": pname, "value": value, "fold": fold,
                         "frame_mae": err.mean(), "video_mae": err.groupby(val["video"]).mean().mean()})
        print(f"fold {fold} done", flush=True)

    per_fold = pd.DataFrame(rows)
    summary = (per_fold.groupby(["model", "param", "value"])[["frame_mae", "video_mae"]]
               .agg(["mean", "std"]).round(2))
    Path("results").mkdir(exist_ok=True)
    per_fold.to_csv("results/remaining_time_sweep_folds.csv", index=False)
    summary.to_csv("results/remaining_time_sweep.csv")
    print(summary.to_string())

    forest = per_fold[per_fold.model == "forest"].groupby("value")["frame_mae"].mean()
    best_depth = int(forest.idxmin())
    test_row = pd.DataFrame([held_out_forest(best_depth)])
    test_row.to_csv("results/remaining_time_forest_tuned_heldout.csv", index=False)
    print(f"\nCV-selected forest depth {best_depth} on held-out surgeries (RBF scores):")
    print(test_row.round(2).to_string(index=False))
