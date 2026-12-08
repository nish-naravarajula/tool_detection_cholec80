
"""Predict remaining surgery time using average training surgery duration."""

import pandas as pd

FOLD = 0


def main():
    labels = pd.read_csv("data/labels.csv")
    folds = pd.read_csv("splits/folds.csv")

    train_videos = folds[folds["fold"] != FOLD]["video"]
    val_videos = folds[folds["fold"] == FOLD]["video"]

    # Estimate each surgery's duration using its last annotated second
    durations = labels.groupby("video")["second"].max() + 1

    # Learn average duration from training surgeries only
    average_duration = durations.loc[train_videos].mean()

    # Predict remaining time for the validation surgeries
    val = labels[labels["video"].isin(val_videos)].copy()

    val["actual_remaining"] = (
        val["video"].map(durations) - val["second"]
    ) / 60

    val["predicted_remaining"] = (
        average_duration - val["second"]
    ).clip(lower=0) / 60

    val["absolute_error"] = (
        val["actual_remaining"] - val["predicted_remaining"]
    ).abs()

    frame_mae = val["absolute_error"].mean()
    video_mae = val.groupby("video")["absolute_error"].mean().mean()

    print("Training surgeries:", len(train_videos))
    print("Validation surgeries:", len(val_videos))
    print(f"Average surgery duration: {average_duration / 60:.2f} minutes")
    print(f"Frame-level MAE: {frame_mae:.2f} minutes")
    print(f"Mean per-surgery MAE: {video_mae:.2f} minutes")


if __name__ == "__main__":
    main()
