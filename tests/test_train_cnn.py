
"""Test CNN training without needing the Cholec80 dataset."""

import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.train_cnn import (
    choose_device,
    limit_samples,
    train_one_epoch,
    validate,
)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(3, 7)

    def forward(self, images):
        return self.fc(self.backbone(images).flatten(1))


class CnnTrainingTest(unittest.TestCase):

    def test_training_updates_parameters_and_evaluates_seven_tools(self):
        torch.manual_seed(0)

        images = torch.randn(12, 3, 8, 8)
        labels = torch.zeros(12, 7)

        labels[:6, 0] = 1
        labels[::2, 1] = 1
        labels[::3, 2] = 1
        labels[::4, 3] = 1
        labels[::5, 4] = 1
        labels[::6, 5] = 1
        labels[::7, 6] = 1

        dataset = TensorDataset(images, labels)
        loader = DataLoader(dataset, batch_size=4)

        model = TinyModel()
        previous = model.fc.weight.detach().clone()

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=0.01
        )

        train_loss = train_one_epoch(
            model, loader, optimizer, torch.device("cpu")
        )

        val_loss, per_tool, scores = validate(
            model, loader, torch.device("cpu")
        )

        self.assertGreater(train_loss, 0)
        self.assertGreater(val_loss, 0)

        self.assertFalse(
            torch.equal(previous, model.fc.weight)
        )

        self.assertEqual(len(per_tool), 7)
        self.assertGreaterEqual(scores["mAP"], 0.0)
        self.assertLessEqual(scores["mAP"], 1.0)

    def test_subsampling_deterministic(self):
        dataset = list(range(20))

        first = limit_samples(dataset, 5, 42)
        second = limit_samples(dataset, 5, 42)

        self.assertEqual(first.indices, second.indices)
        self.assertEqual(len(first), 5)
        self.assertEqual(str(choose_device("cpu")), "cpu")


if __name__ == "__main__":
    unittest.main()
