"""Evaluate a finalized CNN on the untouched Cholec80 test surgeries."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.cnn_model import create_model
from src.evaluate import evaluate
from src.frame_dataset import Cholec80FrameDataset
from src.train_cnn import choose_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="results/cnn_final_10000/final_model.pt",
    )
    parser.add_argument("--output-dir", default="results/cnn_final_10000")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("batch-size must be positive")

    dataset = Cholec80FrameDataset(split="test")
    videos = np.array([
        int(path.parent.name.replace("video", ""))
        for path, _ in dataset.samples
    ])
    seconds = np.array([
        int(path.stem) for path, _ in dataset.samples
    ])

    if set(videos.tolist()) != set(range(41, 81)):
        raise RuntimeError("Unexpected test surgery IDs")
    if len(dataset) != 98194:
        raise RuntimeError("Incomplete held-out test dataset")

    device = choose_device(args.device)
    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True
    )
    model = create_model()
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device).eval()

    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    targets, predictions = [], []
    print(f"Evaluating {len(dataset):,} test frames on {device}", flush=True)

    with torch.inference_mode():
        for batch, (images, labels) in enumerate(loader, start=1):
            logits = model(images.to(device))
            predictions.append(torch.sigmoid(logits).cpu().numpy())
            targets.append(labels.numpy())

            if batch % 200 == 0:
                processed = min(batch * args.batch_size, len(dataset))
                print(f"Processed {processed:,}/{len(dataset):,} frames",
                      flush=True)

    y_true = np.concatenate(targets)
    y_score = np.concatenate(predictions)

    table, metrics = evaluate(y_true, y_score)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    table.to_csv(output / "test_by_tool.csv")
    summary = {
        "checkpoint": args.checkpoint,
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "test_surgeries": 40,
        "test_frames": len(dataset),
        "mAP": float(metrics["mAP"]),
        "mean_F1": float(metrics["mean_F1"]),
        "classification_threshold": 0.5,
    }
    (output / "test_summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    np.savez_compressed(
        output / "test_predictions.npz",
        video=videos,
        second=seconds,
        labels=y_true.astype(np.uint8),
        scores=y_score.astype(np.float32),
    )

    print("\nHELD-OUT TEST RESULTS")
    print(table.round(4).to_string())
    print(f"Test mAP: {summary['mAP']:.4f}")
    print(f"Test mean F1: {summary['mean_F1']:.4f}")
    print(f"Results saved to {output}")


if __name__ == "__main__":
    main()
