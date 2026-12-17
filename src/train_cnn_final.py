"""Train the selected CNN configuration on development surgeries 1-40."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.cnn_model import create_model
from src.frame_dataset import Cholec80FrameDataset
from src.train_cnn import (
    choose_device,
    compute_pos_weight,
    limit_samples,
    train_one_epoch,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results/cnn_final")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("Invalid training configuration")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    full_dataset = Cholec80FrameDataset(split="train_full")
    dataset = limit_samples(full_dataset, args.max_train_samples, args.seed)

    indices = dataset.indices if hasattr(dataset, "indices") else range(len(full_dataset))
    videos = {
        int(full_dataset.samples[int(i)][0].parent.name.replace("video", ""))
        for i in indices
    }
    if videos != set(range(1, 41)):
        raise RuntimeError("Selected training frames must cover all 40 development surgeries")

    device = choose_device(args.device)
    weights = compute_pos_weight(dataset)
    print(f"Device: {device}")
    print(f"Training frames: {len(dataset)}")
    print(f"Development surgeries: {len(videos)}")
    print(f"Positive-class weights: {weights.tolist()}")
    print("No validation or test data used in final training.", flush=True)

    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    model = create_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    history = []

    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(
            model, loader, optimizer, device, pos_weight=weights
        )
        print(f"Epoch {epoch}/{args.epochs}: train_loss={loss:.4f}", flush=True)
        history.append({"epoch": epoch, "train_loss": loss})

        torch.save(
            {"model_state_dict": model.state_dict(),
             "epoch": epoch, "seed": args.seed},
            output / "final_model.pt",
        )
        (output / "training_history.json").write_text(
            json.dumps({
                "mode": "final_training",
                "training_frames": len(dataset),
                "training_surgeries": len(videos),
                "seed": args.seed,
                "lr": args.lr,
                "batch_size": args.batch_size,
                "positive_class_weights": weights.tolist(),
                "epochs": history,
            }, indent=2)
        )

    print(f"Final checkpoint saved: {output / 'final_model.pt'}")


if __name__ == "__main__":
    main()
