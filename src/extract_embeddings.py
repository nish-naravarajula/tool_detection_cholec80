from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights

DATA_DIR = Path("data")
OUT = DATA_DIR / "features" / "resnet18.npy"
BATCH_SIZE = 32

TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


class FrameDataset(Dataset):
    def __init__(self, labels):
        self.labels = labels.reset_index(drop=True)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        row = self.labels.iloc[i]
        path = DATA_DIR / "frames" / f"video{row.video:02d}" / f"{row.second:05d}.jpg"
        image = Image.open(path).convert("RGB")
        return TRANSFORM(image)


if __name__ == "__main__":
    device = ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print("device:", device)

    labels = pd.read_csv(DATA_DIR / "labels.csv")

    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Identity()
    model = model.to(device).eval()

    loader = DataLoader(FrameDataset(labels), batch_size=BATCH_SIZE,
                        shuffle=False, num_workers=0)

    chunks = []
    with torch.no_grad():
        for batch in loader:
            feats = model(batch.to(device))
            chunks.append(feats.cpu().numpy())
            print(f"{len(chunks) * BATCH_SIZE} / {len(labels)}", end="\r")

    features = np.concatenate(chunks).astype(np.float32)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.save(OUT, features)
    print("\nsaved", features.shape)