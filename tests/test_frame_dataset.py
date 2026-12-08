"""Small synthetic test: no Cholec80 download required."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from PIL import Image

from src.frame_dataset import Cholec80FrameDataset, TOOLS


class FrameDatasetTest(unittest.TestCase):
    def test_surgery_grouped_split_and_tensor_shapes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = []
            for video in (1, 3, 41):
                rows.append({"video": video, "second": 0, **{tool: int(tool == "Grasper") for tool in TOOLS}})
                image_dir = root / "frames" / f"video{video:02d}"
                image_dir.mkdir(parents=True)
                Image.new("RGB", (224, 224), "blue").save(image_dir / "00000.jpg")

            labels_csv = root / "labels.csv"
            folds_csv = root / "folds.csv"
            pd.DataFrame(rows).to_csv(labels_csv, index=False)
            pd.DataFrame({"video": [1, 3], "fold": [3, 0]}).to_csv(folds_csv, index=False)

            options = dict(labels_csv=labels_csv, frames_dir=root / "frames", folds_csv=folds_csv, validation_fold=0)
            train = Cholec80FrameDataset(**options, split="train")
            val = Cholec80FrameDataset(**options, split="val")

            self.assertEqual(len(train), 1)
            self.assertEqual(len(val), 1)
            self.assertEqual(train.samples[0][0].parent.name, "video01")
            self.assertEqual(val.samples[0][0].parent.name, "video03")
            self.assertNotIn("video41", [item[0].parent.name for ds in (train, val) for item in ds.samples])
            image, labels = train[0]
            self.assertEqual(tuple(image.shape), (3, 224, 224))
            self.assertEqual(tuple(labels.shape), (7,))
            self.assertEqual(labels.tolist(), [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
