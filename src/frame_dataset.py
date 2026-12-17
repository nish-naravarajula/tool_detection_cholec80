"""Load Cholec80 frames and seven multi-label targets for surgery-grouped CV."""
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.image_transforms import get_image_transform

TOOLS = ["Grasper", "Bipolar", "Hook", "Scissors", "Clipper", "Irrigator", "SpecimenBag"]


class Cholec80FrameDataset(Dataset):
    """One sample is a 1-FPS JPEG frame and its seven tool-presence labels.

    Only videos 1-40 are eligible for training/validation. A held-out fold
    selects validation surgeries; the other four folds are training surgeries.
    Missing frames are skipped to support small, partially downloaded subsets.
    """

    def __init__(
        self,
        labels_csv="data/labels.csv",
        frames_dir="data/frames",
        folds_csv="splits/folds.csv",
        validation_fold=0,
        split="train",
        transform=None,
    ):
        if split not in ("train", "val", "train_full", "test"):
            raise ValueError("Invalid dataset split")
        if validation_fold not in range(5):
            raise ValueError("validation_fold must be 0, 1, 2, 3, or 4")

        labels = pd.read_csv(labels_csv)
        folds = pd.read_csv(folds_csv)
        required = {"video", "second", *TOOLS}
        if not required.issubset(labels.columns):
            raise ValueError(f"Missing label columns: {sorted(required - set(labels.columns))}")
        if not {"video", "fold"}.issubset(folds.columns):
            raise ValueError("folds.csv must include 'video' and 'fold'")
        if folds["video"].duplicated().any():
            raise ValueError("Each surgery must have exactly one CV fold")
        if labels[["video", "second"]].duplicated().any():
            raise ValueError("Duplicate video/second pairs found in labels")

        # Only videos 1-40 are eligible for training.
        if not set(folds["video"]).issubset(set(range(1, 41))):
            raise ValueError("CV folds may only contain development videos 1-40")

        if split == "test":
            rows = labels[labels["video"].between(41, 80)].copy()
        else:
            rows = labels.merge(
                folds[["video", "fold"]],
                on="video",
                how="inner",
                validate="many_to_one",
            )
            if split == "train":
                rows = rows[rows["fold"] != validation_fold]
            elif split == "val":
                rows = rows[rows["fold"] == validation_fold]

        frames_dir = Path(frames_dir)
        self.transform = transform if transform is not None else get_image_transform()
        self.samples = []
        missing = 0
        for row in rows.itertuples(index=False):
            path = frames_dir / f"video{int(row.video):02d}" / f"{int(row.second):05d}.jpg"
            if path.is_file():
                targets = torch.tensor([float(getattr(row, tool)) for tool in TOOLS], dtype=torch.float32)
                self.samples.append((path, targets))
            else:
                missing += 1

        print(f"{split}: {len(self.samples)} frames found; {missing} labeled frames missing on disk")
        if not self.samples:
            raise FileNotFoundError(f"No matching {split} frames found under {frames_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, targets = self.samples[index]
        with Image.open(path) as image:
            image_tensor = self.transform(image.convert("RGB"))
        return image_tensor, targets
