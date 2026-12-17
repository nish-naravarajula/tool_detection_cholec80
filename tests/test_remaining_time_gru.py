"""Tests for remaining-time GRU sequence construction and training."""

import unittest

import numpy as np
import pandas as pd
import torch

from src.remaining_time_gru import (
    FEATURES,
    RemainingTimeGRU,
    SurgeryWindows,
)


class RemainingTimeGRUTest(unittest.TestCase):
    def test_windows_respect_surgery_boundaries(self):
        frames = pd.DataFrame({
            "video": [1, 1, 1, 2, 2, 2],
            "remaining_min": [5, 4, 3, 6, 5, 4],
            **{
                name: np.arange(6, dtype=np.float32)
                if i == 0 else np.zeros(6, dtype=np.float32)
                for i, name in enumerate(FEATURES)
            },
        })

        dataset = SurgeryWindows(
            frames,
            np.arange(6),
            np.zeros(8, dtype=np.float32),
            np.ones(8, dtype=np.float32),
            window=3,
        )

        self.assertEqual(dataset[2][0][:, 0].tolist(), [0, 1, 2])
        self.assertEqual(dataset[3][0][:, 0].tolist(), [3, 3, 3])
        self.assertEqual(dataset[4][0][:, 0].tolist(), [3, 3, 4])

    def test_gru_forward_and_backward(self):
        torch.manual_seed(42)
        model = RemainingTimeGRU()

        x = torch.randn(4, 120, 8)
        target = torch.rand(4)

        predictions = model(x)
        loss = torch.nn.functional.smooth_l1_loss(
            predictions, target
        )
        loss.backward()

        self.assertEqual(tuple(predictions.shape), (4,))
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(all(
            p.grad is not None and torch.isfinite(p.grad).all().item()
            for p in model.parameters()
        ))


if __name__ == "__main__":
    unittest.main()
