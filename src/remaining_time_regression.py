
"""Predict remaining surgery time using elapsed time and tool history."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TOOLS = ["Grasper", "Bipolar", "Hook", "Scissors",
         "Clipper", "Irrigator", "SpecimenBag"]

FOLD = 0


def main():
    labels = pd.read_csv("data/labels.csv")
    folds = pd.read_csv("splits/folds.csv")

    labels = labels.sort_values(["video", "second"]).reset_index(drop=True)

    # Estimate total duration using the last annotated second
    durations = labels.groupby("video")["second"].max() + 1

    labels["elapsed_min"] = labels["second"] / 60
    labels["remaining_min"] = (
        labels["video"].map(durations) - labels["second"]
    ) / 60

    # Calculate tool usage using only current and earlier frames
    frame_counts = labels.groupby("video").cumcount() + 1

    for tool in TOOLS:
        labels[f"{tool}_history"] = (
            labels.groupby("video")[tool].cumsum() / frame_counts
        )

    features = (
        ["elapsed_min"] + TOOLS +
        [f"{tool}_history" for tool in TOOLS]
    )

    train_videos = folds[folds["fold"] != FOLD]["video"]
    val_videos = folds[folds["fold"] == FOLD]["video"]

    train = labels[labels["video"].isin(train_videos)]
    val = labels[labels["video"].isin(val_videos)].copy()

    model = make_pipeline(
        StandardScaler(),
        Ridge(alpha=10.0)
    )

    model.fit(train[features], train["remaining_min"])

    val["predicted"] = np.maximum(model.predict(val[features]), 0)
    val["error"] = abs(val["remaining_min"] - val["predicted"])

    frame_mae = val["error"].mean()
    video_mae = val.groupby("video")["error"].mean().mean()

    # Compare with the average-duration baseline on the same videos
    avg_duration = durations.loc[train_videos].mean()

    baseline = np.maximum(
        (avg_duration - val["second"]) / 60, 0
    )
    baseline_error = abs(val["remaining_min"] - baseline)

    print("Training surgeries:", len(train_videos))
    print("Validation surgeries:", len(val_videos))
    print(f"Baseline frame MAE: {baseline_error.mean():.2f} minutes")
    print(f"Ridge frame MAE: {frame_mae:.2f} minutes")
    print(f"Ridge mean per-surgery MAE: {video_mae:.2f} minutes")


if __name__ == "__main__":
    main()
