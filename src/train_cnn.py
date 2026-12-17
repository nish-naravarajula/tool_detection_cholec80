
"""Train and validate ResNet-18 on Cholec80 using surgery-grouped folds."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.cnn_model import create_model
from src.evaluate import evaluate
from src.frame_dataset import Cholec80FrameDataset


def choose_device(requested="auto"):
    if requested != "auto":
        device = torch.device(requested)
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable")
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        return device

    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def limit_samples(dataset, count, seed):
    if count is None or count >= len(dataset):
        return dataset
    if count <= 0:
        raise ValueError("Sample limit must be positive")

    rng = np.random.default_rng(seed)
    indices = rng.choice(len(dataset), size=count, replace=False).tolist()
    return Subset(dataset, indices)


def compute_pos_weight(dataset):
    """Compute capped positive-label weights from training examples only."""
    base = dataset.dataset if isinstance(dataset, Subset) else dataset
    indices = dataset.indices if isinstance(dataset, Subset) else range(len(base))
    targets = torch.stack([base.samples[int(i)][1] for i in indices])
    positives = targets.sum(dim=0)
    negatives = len(indices) - positives
    weights = (negatives / positives.clamp_min(1)).clamp(1.0, 20.0)
    return torch.where(positives > 0, weights, torch.ones_like(weights))


def train_one_epoch(model, loader, optimizer, device, freeze_backbone=False, pos_weight=None):
    model.train()

    if freeze_backbone:
        model.eval()
        model.fc.train()

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight.to(device) if pos_weight is not None else None
    )
    running_loss = 0.0
    samples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        samples += images.size(0)

    if samples == 0:
        raise ValueError("Training loader is empty")

    return running_loss / samples


def validate(model, loader, device):
    model.eval()
    criterion = nn.BCEWithLogitsLoss()

    running_loss = 0.0
    samples = 0
    targets = []
    predictions = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            running_loss += loss.item() * images.size(0)
            samples += images.size(0)

            targets.append(labels.cpu().numpy())
            predictions.append(torch.sigmoid(logits).cpu().numpy())

    if samples == 0:
        raise ValueError("Validation loader is empty")

    table, metrics = evaluate(
        np.concatenate(targets),
        np.concatenate(predictions),
    )

    return running_loss / samples, table, metrics


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--labels-csv", default="data/labels.csv")
    parser.add_argument("--frames-dir", default="data/frames")
    parser.add_argument("--folds-csv", default="splits/folds.csv")
    parser.add_argument("--validation-fold", type=int, choices=range(5), default=0)

    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)

    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)

    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--class-weighting", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")

    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default=None)

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("epochs, batch-size and learning rate must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = choose_device(args.device)
    print(f"Device: {device}")
    print(f"Validation fold: {args.validation_fold}")

    options = {
        "labels_csv": args.labels_csv,
        "frames_dir": args.frames_dir,
        "folds_csv": args.folds_csv,
        "validation_fold": args.validation_fold,
    }

    train_dataset = Cholec80FrameDataset(split="train", **options)
    val_dataset = Cholec80FrameDataset(split="val", **options)

    train_dataset = limit_samples(
        train_dataset, args.max_train_samples, args.seed
    )
    val_dataset = limit_samples(
        val_dataset, args.max_val_samples, args.seed + 1
    )

    print(f"Training frames: {len(train_dataset)}")
    print(f"Validation frames: {len(val_dataset)}")

    pos_weight = compute_pos_weight(train_dataset) if args.class_weighting else None
    if pos_weight is not None:
        print("Positive-class weights:", pos_weight.tolist())

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = create_model().to(device)

    if args.freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad_(False)

        for parameter in model.fc.parameters():
            parameter.requires_grad_(True)

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.lr,
    )

    output_dir = Path(
        args.output_dir or f"results/cnn_fold_{args.validation_fold}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    history = []
    best_map = -float("inf")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, device,
            args.freeze_backbone, pos_weight=pos_weight
        )

        val_loss, table, metrics = validate(
            model, val_loader, device
        )

        print(
            f"Epoch {epoch}/{args.epochs}: "
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} "
            f"mAP={metrics['mAP']:.4f} "
            f"mean_F1={metrics['mean_F1']:.4f}"
        )
        print(table.round(3).to_string())

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_mAP": float(metrics["mAP"]),
            "val_mean_F1": float(metrics["mean_F1"]),
        })

        table.to_csv(output_dir / "latest_validation_by_tool.csv")

        with (output_dir / "training_history.json").open("w") as fp:
            json.dump({
                "fold": args.validation_fold,
                "seed": args.seed,
                "freeze_backbone": args.freeze_backbone,
                "class_weighting": args.class_weighting,
                "positive_class_weights": (
                    pos_weight.tolist() if pos_weight is not None else None
                ),
                "training_frames": len(train_dataset),
                "validation_frames": len(val_dataset),
                "epochs": history,
            }, fp, indent=2)

        if np.isfinite(metrics["mAP"]) and metrics["mAP"] > best_map:
            best_map = metrics["mAP"]

            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "fold": args.validation_fold,
            }, output_dir / "best_model.pt")

    print(f"Outputs written to {output_dir}")
    print("Only validation metrics computed; test surgeries 41-80 excluded.")


if __name__ == "__main__":
    main()
