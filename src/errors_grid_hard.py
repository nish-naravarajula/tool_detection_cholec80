"""Error grid for the four hardest tools only (for the report). Run from the project root."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, str(Path("src").resolve()))
from evaluate import TOOLS, smooth
from error_analysis import pick

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "results/errors_grid_hard.png")
SHOW = ["Bipolar", "Scissors", "Clipper", "Irrigator"]
K = 3

labels = pd.read_csv("data/labels.csv")
test = labels[labels.split == "test"].reset_index(drop=True)
videos = test.video.astype(int).to_numpy()
seconds = test.second.astype(int).to_numpy()
y = test[TOOLS].to_numpy()
s = smooth(np.load("results/rbf_resnet18_test_scores.npy"), test.video)

fig, axes = plt.subplots(len(SHOW), 2 * K, figsize=(2 * K * 1.7, len(SHOW) * 1.85))
for r, tool in enumerate(SHOW):
    k = TOOLS.index(tool)
    present = np.where(y[:, k] == 1)[0]
    absent = np.where(y[:, k] == 0)[0]
    cells = [(i, "MISSED") for i in pick(present[np.argsort(s[present, k])], videos, K)] + \
            [(i, "FALSE ALARM") for i in pick(absent[np.argsort(-s[absent, k])], videos, K)]
    for j, (i, kind) in enumerate(cells):
        ax = axes[r, j]
        with Image.open(f"data/frames/video{videos[i]:02d}/{seconds[i]:05d}.jpg") as img:
            ax.imshow(img.copy())
        ax.set_xticks([])
        ax.set_yticks([])
        on = ", ".join(t for t, f in zip(TOOLS, y[i]) if f) or "no tool"
        ax.set_title(f"{kind}  v{videos[i]} {seconds[i]}s\non screen: {on}", fontsize=6.5)
    axes[r, 0].set_ylabel(tool, fontsize=10)
fig.tight_layout()
fig.savefig(OUT, dpi=200)
print("saved", OUT)

