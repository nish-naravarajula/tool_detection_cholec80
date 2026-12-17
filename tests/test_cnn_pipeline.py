"""Tests for CNN dataset isolation and class weighting."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Subset

from src.frame_dataset import Cholec80FrameDataset, TOOLS
from src.train_cnn import compute_pos_weight


class TestCNNDatasetSplits(unittest.TestCase):
    def test_development_and_test_surgeries_are_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames = root / "frames"
            videos = [1, 2, 40, 41, 80]
            rows = []

            for video in videos:
                folder = frames / f"video{video:02d}"
                folder.mkdir(parents=True)
                Image.new("RGB", (8, 8)).save(folder / "00000.jpg")
                rows.append({
                    "video": video,
                    "second": 0,
                    **{tool: 0 for tool in TOOLS},
                })

            labels_path = root / "labels.csv"
            folds_path = root / "folds.csv"

            pd.DataFrame(rows).to_csv(labels_path, index=False)
            pd.DataFrame({
                "video": range(1, 41),
                "fold": [video % 5 for video in range(1, 41)],
            }).to_csv(folds_path, index=False)

            options = {
                "labels_csv": labels_path,
                "frames_dir": frames,
                "folds_csv": folds_path,
                "validation_fold": 0,
            }

            def selected_videos(split):
                dataset = Cholec80FrameDataset(split=split, **options)
                return {
                    int(path.parent.name.replace("video", ""))
                    for path, _ in dataset.samples
                }

            self.assertEqual(selected_videos("train"), {1, 2})
            self.assertEqual(selected_videos("val"), {40})
            self.assertEqual(selected_videos("train_full"), {1, 2, 40})
            self.assertEqual(selected_videos("test"), {41, 80})


class TestCNNClassWeighting(unittest.TestCase):
    def test_weights_use_only_selected_training_samples(self):
        class DummyDataset:
            def __init__(self):
                self.samples = [
                    (None, torch.tensor(row, dtype=torch.float32))
                    for row in [
                        [1, 0, 0, 1, 0, 0, 0],
                        [0, 1, 0, 0, 0, 0, 0],
                        [0, 1, 0, 0, 0, 0, 0],
                        [0, 1, 0, 0, 0, 0, 0],
                    ]
                ]

            def __len__(self):
                return len(self.samples)

        dataset = DummyDataset()

        full_weights = compute_pos_weight(dataset)
        subset_weights = compute_pos_weight(Subset(dataset, [0, 1, 2]))

        self.assertTrue(torch.allclose(
            full_weights,
            torch.tensor([3., 1., 1., 3., 1., 1., 1.])
        ))
        self.assertTrue(torch.allclose(
            subset_weights,
            torch.tensor([2., 1., 1., 2., 1., 1., 1.])
        ))


if __name__ == "__main__":
    unittest.main()
