
"""Predict remaining surgery time using elapsed time and tool history."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

TOOLS = [
    "Grasper", "Bipolar", "Hook", "Scissors",
    "Clipper", "Irrigator", "SpecimenBag"
]


def main(fold, source="annotations"):
    print(f"\n--- Fold {fold} ---", flush=True)

    labels = pd.read_csv("data/labels.csv")
    folds = pd.read_csv("splits/folds.csv")

    labels = labels.sort_values(
        ["video", "second"]
    ).reset_index(drop=True)

    if source == "rbf":
        tool_cols = [f"score_{name}" for name in TOOLS]
        for subset, filename in [
            ("train", "results/rbf_resnet18_oof.npy"),
            ("test", "results/rbf_resnet18_test_scores.npy"),
        ]:
            mask = labels["split"] == subset
            scores = np.load(filename, allow_pickle=False)
            assert scores.shape == (int(mask.sum()), len(TOOLS))
            assert np.isfinite(scores).all()
            labels.loc[mask, tool_cols] = scores
    else:
        tool_cols = TOOLS

    # Estimate total duration using the last annotated second
    durations = labels.groupby("video")["second"].max() + 1

    labels["elapsed_min"] = labels["second"] / 60
    labels["remaining_min"] = (
        labels["video"].map(durations) - labels["second"]
    ) / 60

    # Calculate tool usage using only current and earlier frames
    frame_counts = labels.groupby("video").cumcount() + 1

    for tool in tool_cols:
        labels[f"{tool}_history"] = (
            labels.groupby("video")[tool].cumsum() / frame_counts
        )

    features = (
        ["elapsed_min"] + tool_cols +
        [f"{tool}_history" for tool in tool_cols]
    )

    # Split by surgery to prevent train/validation overlap
    if fold == "test":
        train_videos = labels.loc[labels["split"] == "train", "video"].unique()
        val_videos = labels.loc[labels["split"] == "test", "video"].unique()
        assert len(train_videos) == len(val_videos) == 40
        assert set(train_videos).isdisjoint(val_videos)
    else:
        train_videos = folds[folds["fold"] != fold]["video"]
        val_videos = folds[folds["fold"] == fold]["video"]

    train = labels[labels["video"].isin(train_videos)]
    val = labels[labels["video"].isin(val_videos)].copy()

    # Baseline: average training surgery duration minus elapsed time
    avg_duration = durations.loc[train_videos].mean()

    baseline = np.maximum(
        (avg_duration - val["second"]) / 60, 0
    )
    baseline_error = abs(val["remaining_min"] - baseline)

    baseline_frame_mae = baseline_error.mean()
    baseline_video_mae = (
        baseline_error.groupby(val["video"]).mean().mean()
    )

    # Ridge Regression
    model = make_pipeline(
        StandardScaler(),
        Ridge(alpha=10.0)
    )

    model.fit(train[features], train["remaining_min"])

    val["predicted"] = np.maximum(
        model.predict(val[features]), 0
    )
    val["error"] = abs(
        val["remaining_min"] - val["predicted"]
    )

    frame_mae = val["error"].mean()
    video_mae = val.groupby("video")["error"].mean().mean()

    # Degree-2 polynomial Ridge for nonlinear tool-time interactions
    poly = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=2, include_bias=False),
        StandardScaler(),
        Ridge(alpha=10.0)
    )

    poly.fit(train[features], train["remaining_min"])

    val["poly_predicted"] = np.maximum(
        poly.predict(val[features]), 0
    )
    val["poly_error"] = np.abs(
        val["remaining_min"] - val["poly_predicted"]
    )

    poly_frame_mae = val["poly_error"].mean()
    poly_video_mae = val.groupby("video")["poly_error"].mean().mean()

    # Random Forest Regression
    forest = RandomForestRegressor(
        n_estimators=50,
        max_depth=12,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1
    )

    forest.fit(train[features], train["remaining_min"])

    val["forest_predicted"] = np.maximum(
        forest.predict(val[features]), 0
    )

    val["forest_error"] = abs(
        val["remaining_min"] - val["forest_predicted"]
    )

    forest_frame_mae = val["forest_error"].mean()
    forest_video_mae = (
        val.groupby("video")["forest_error"].mean().mean()
    )

    # Report validation results
    print("Training surgeries:", len(train_videos))
    print("Validation surgeries:", len(val_videos))

    print(f"Baseline frame MAE: {baseline_frame_mae:.2f} minutes")
    print(f"Baseline mean per-surgery MAE: {baseline_video_mae:.2f} minutes")

    print(f"Ridge frame MAE: {frame_mae:.2f} minutes")
    print(f"Ridge mean per-surgery MAE: {video_mae:.2f} minutes")

    print(f"Polynomial Ridge frame MAE: {poly_frame_mae:.2f} minutes")
    print(f"Polynomial Ridge mean per-surgery MAE: {poly_video_mae:.2f} minutes")

    print(f"Random Forest frame MAE: {forest_frame_mae:.2f} minutes")
    print(f"Random Forest mean per-surgery MAE: {forest_video_mae:.2f} minutes")

    return {
        "fold": fold,
        "baseline_frame_mae": baseline_frame_mae,
        "baseline_video_mae": baseline_video_mae,
        "ridge_frame_mae": frame_mae,
        "ridge_video_mae": video_mae,
        "poly_frame_mae": poly_frame_mae,
        "poly_video_mae": poly_video_mae,
        "forest_frame_mae": forest_frame_mae,
        "forest_video_mae": forest_video_mae,
    }


if __name__ == "__main__":
    from pathlib import Path

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tools",
        choices=["annotations", "rbf"],
        default="annotations"
    )
    parser.add_argument("--held-out", action="store_true")
    args = parser.parse_args()

    if args.tools == "rbf" and not args.held_out:
        parser.error(
            "RBF predictions are not safe for this 5-fold evaluation. "
            "Use --held-out instead."
        )

    if args.held_out:
        results = pd.DataFrame([main("test", args.tools)])
        output = "results/remaining_time_" + args.tools + "_heldout.csv"
        print("\n--- Held-out Test Results ---")
        print(results.to_string(index=False))
    else:
        results = pd.DataFrame([
            main(fold, args.tools) for fold in range(5)
        ])
        output = (
            "results/remaining_time_rbf_cv.csv"
            if args.tools == "rbf" else "results/remaining_time_cv.csv"
        )
        print("\n--- 5-Fold Average ---")
        print(results.drop(columns="fold").mean().round(2))

    Path("results").mkdir(exist_ok=True)
    results.to_csv(output, index=False)
