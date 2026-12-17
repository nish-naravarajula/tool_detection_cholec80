"""Predict remaining surgery time using causal tool-score sequences."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

TOOLS = [
    "Grasper", "Bipolar", "Hook", "Scissors",
    "Clipper", "Irrigator", "SpecimenBag"
]
FEATURES = ["elapsed_min"] + [f"score_{tool}" for tool in TOOLS]


class SurgeryWindows(Dataset):
    """Construct history windows without crossing surgery boundaries."""

    def __init__(self, frames, indices, mean, std, window=120):
        self.x = (
            frames[FEATURES].to_numpy(dtype=np.float32) - mean
        ) / std
        self.y = frames["remaining_min"].to_numpy(dtype=np.float32)
        self.video = frames["video"].to_numpy()
        self.indices = np.asarray(indices)
        self.window = window

        starts = frames.groupby("video", sort=False).head(1).index.to_numpy()
        positions = np.searchsorted(
            starts, np.arange(len(frames)), side="right"
        ) - 1
        self.starts = starts[positions]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = int(self.indices[index])
        start = max(int(self.starts[i]), i - self.window + 1)
        sequence = self.x[start:i + 1]

        if len(sequence) < self.window:
            padding = self.window - len(sequence)
            sequence = np.pad(
                sequence, ((padding, 0), (0, 0)), mode="edge"
            )

        return (
            torch.from_numpy(sequence.copy()),
            torch.tensor(self.y[i] / 30, dtype=torch.float32),
            int(self.video[i]),
        )


class RemainingTimeGRU(nn.Module):
    def __init__(self, input_size=8, hidden_size=64):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x):
        _, hidden = self.gru(x)
        return self.output(hidden[-1]).squeeze(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--stride", type=int, default=20)
    parser.add_argument("--window", type=int, default=120)
    parser.add_argument(
        "--evaluation", choices=["validation", "test"],
        default="validation"
    )
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument(
        "--stage-analysis", action="store_true",
        help="Save early/middle/late MAE without overwriting original results"
    )
    args = parser.parse_args()

    if args.stage_analysis and args.evaluation != "test":
        parser.error("--stage-analysis requires --evaluation test")

    if min(args.epochs, args.stride, args.window) <= 0:
        parser.error("epochs, stride, and window must be positive")

    torch.manual_seed(42)
    np.random.seed(42)

    labels = pd.read_csv("data/labels.csv")

    assert not labels.duplicated(["video", "second"]).any()
    assert labels[["video", "second"]].reset_index(drop=True).equals(
        labels.sort_values(["video", "second"])[
            ["video", "second"]
        ].reset_index(drop=True)
    )

    for split, suffix in [
        ("train", "oof"),
        ("test", "test_scores"),
    ]:
        path = Path(f"results/rbf_resnet18_{suffix}.npy")
        scores = np.load(path, allow_pickle=False)
        mask = labels["split"] == split

        assert scores.shape == (int(mask.sum()), 7)
        assert np.isfinite(scores).all()

        labels.loc[mask, FEATURES[1:]] = scores

    assert set(labels.loc[labels.split == "train", "video"]) == set(
        range(1, 41)
    )
    assert set(labels.loc[labels.split == "test", "video"]) == set(
        range(41, 81)
    )

    durations = labels.groupby("video")["second"].max() + 1
    labels["elapsed_min"] = labels["second"] / 60
    labels["remaining_min"] = (
        labels["video"].map(durations) - labels["second"]
    ) / 60

    if args.evaluation == "validation":
        folds = pd.read_csv("splits/folds.csv")
        train_videos = set(folds.loc[folds["fold"] != args.fold, "video"])
        val_videos = set(folds.loc[folds["fold"] == args.fold, "video"])

        assert len(train_videos) == 32
        assert len(val_videos) == 8
        assert train_videos.isdisjoint(val_videos)

        train = labels[labels["video"].isin(train_videos)].reset_index(drop=True)
        test = labels[labels["video"].isin(val_videos)].reset_index(drop=True)
    else:
        train = labels[labels["split"] == "train"].reset_index(drop=True)
        test = labels[labels["split"] == "test"].reset_index(drop=True)

    mean = train[FEATURES].mean().to_numpy(dtype=np.float32)
    std = train[FEATURES].std(ddof=0).to_numpy(dtype=np.float32)
    std = np.where(std > 1e-6, std, 1.0)

    train_indices = np.flatnonzero(
        train["second"].to_numpy() % args.stride == 0
    )

    train_data = SurgeryWindows(
        train, train_indices, mean, std, args.window
    )
    test_data = SurgeryWindows(
        test, np.arange(len(test)), mean, std, args.window
    )

    train_loader = DataLoader(
        train_data, batch_size=64, shuffle=True, num_workers=0
    )
    test_loader = DataLoader(
        test_data, batch_size=128, shuffle=False, num_workers=0
    )

    device = (
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"Device: {device}, training samples: {len(train_data)}, "
        f"evaluation frames: {len(test_data)}",
        flush=True
    )

    model = RemainingTimeGRU().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.001, weight_decay=1e-4
    )
    loss_function = nn.SmoothL1Loss()

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0

        for x, y, _ in train_loader:
            optimizer.zero_grad()
            prediction = model(x.to(device))
            loss = loss_function(prediction, y.to(device))

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item() * len(y)

        print(
            f"Epoch {epoch + 1}/{args.epochs}, "
            f"training loss: {total_loss / len(train_data):.4f}",
            flush=True
        )

    model.eval()
    errors = []
    video_ids = []

    with torch.inference_mode():
        for x, y, videos in test_loader:
            predictions = (
                model(x.to(device)).cpu().numpy() * 30
            ).clip(min=0)

            errors.append(
                np.abs(predictions - y.numpy() * 30)
            )
            video_ids.append(videos.numpy())

    errors = np.concatenate(errors)
    video_ids = np.concatenate(video_ids)

    frame_mae = float(errors.mean())
    video_mae = float(
        pd.Series(errors).groupby(video_ids).mean().mean()
    )

    print(f"GRU {args.evaluation} frame MAE: {frame_mae:.2f} minutes")
    print(f"GRU {args.evaluation} per-surgery MAE: {video_mae:.2f} minutes")

    if args.stage_analysis:
        if len(errors) != len(test) or not np.array_equal(
            video_ids, test["video"].to_numpy()
        ):
            raise RuntimeError("Prediction and frame ordering mismatch")

        elapsed = test["elapsed_min"].to_numpy()
        duration = elapsed + test["remaining_min"].to_numpy()
        if np.any(duration <= 0):
            raise RuntimeError("Invalid surgery duration")

        progress = elapsed / duration
        stage_ids = np.minimum((progress * 3).astype(int), 2)

        rows = []
        for stage_id, stage in enumerate(("early", "middle", "late")):
            mask = stage_ids == stage_id
            if not mask.any():
                raise RuntimeError(f"No frames found for {stage} stage")

            per_video = pd.Series(
                errors[mask]
            ).groupby(video_ids[mask]).mean()

            rows.append({
                "stage": stage,
                "frames": int(mask.sum()),
                "surgeries": int(len(per_video)),
                "frame_mae_min": float(errors[mask].mean()),
                "video_mae_min": float(per_video.mean()),
            })

        Path("results").mkdir(exist_ok=True)
        output = Path("results/remaining_time_gru_stages_heldout.csv")
        table = pd.DataFrame(rows)
        table.to_csv(output, index=False)

        print("\\nGRU held-out surgery-stage analysis:")
        print(table.to_string(index=False))
        print(f"Stage analysis saved to {output}")
        print("Original held-out summary was not overwritten.")
        return

    Path("results").mkdir(exist_ok=True)
    output = (
        f"results/remaining_time_gru_fold{args.fold}.csv"
        if args.evaluation == "validation"
        else "results/remaining_time_gru_heldout.csv"
    )
    pd.DataFrame([{
        "model": "gru",
        "evaluation": args.evaluation,
        "fold": args.fold if args.evaluation == "validation" else "test",
        "frame_mae": frame_mae,
        "video_mae": video_mae,
        "epochs": args.epochs,
        "train_stride": args.stride,
        "window": args.window,
    }]).to_csv(
        output,
        index=False
    )


if __name__ == "__main__":
    main()
