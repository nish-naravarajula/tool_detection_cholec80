import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import TOOLS, evaluate, smooth

R = Path("results")
NAME = "rbf_resnet18"
K = 3


def pick(order, videos, k):
    """First k frames from the ranked list, at most one per video."""
    chosen, seen = [], set()
    for i in order:
        if videos[i] in seen:
            continue
        chosen.append(i)
        seen.add(videos[i])
        if len(chosen) == k:
            break
    return chosen


if __name__ == "__main__":
    labels = pd.read_csv("data/labels.csv")
    test = labels[labels.split == "test"].reset_index(drop=True)
    videos = test.video.astype(int).to_numpy()
    seconds = test.second.astype(int).to_numpy()
    y = test[TOOLS].to_numpy()
    s = smooth(np.load(R / f"{NAME}_test_scores.npy"), test.video)
    thr = pd.read_csv(R / f"{NAME}_test.csv", index_col="tool").loc[TOOLS, "threshold_smoothed"].to_numpy()
    pred = s >= thr

    # 1) how many hits, misses and false alarms per tool
    rows = []
    for k, tool in enumerate(TOOLS):
        tp = int((pred[:, k] & (y[:, k] == 1)).sum())
        fp = int((pred[:, k] & (y[:, k] == 0)).sum())
        fn = int((~pred[:, k] & (y[:, k] == 1)).sum())
        rows.append({"tool": tool, "present": int(y[:, k].sum()), "hits": tp, "false_alarms": fp,
                     "missed": fn, "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1)})
    counts = pd.DataFrame(rows).set_index("tool").round(3)
    counts.to_csv(R / "errors_by_tool.csv")
    print("errors per tool:\n", counts.to_string())

    # 2) false alarms: which tools were really on screen?
    confusion = pd.DataFrame(index=TOOLS, columns=TOOLS + ["no tool"], dtype=float)
    for k, tool in enumerate(TOOLS):
        fa = pred[:, k] & (y[:, k] == 0)
        if fa.any():
            confusion.loc[tool, TOOLS] = y[fa].mean(axis=0)
            confusion.loc[tool, "no tool"] = (y[fa].sum(axis=1) == 0).mean()
    confusion = confusion.round(2)
    confusion.to_csv(R / "false_alarm_context.csv")
    print("\nfalse alarms (rows) vs what was actually on screen (share of those frames):\n", confusion.to_string())

    # 3) which test surgeries are hardest
    per_video = []
    for v, idx in test.groupby("video").indices.items():
        _, summ = evaluate(y[idx], s[idx])
        per_video.append({"video": int(v), "frames": len(idx), "mAP": round(float(summ["mAP"]), 3)})
    per_video = pd.DataFrame(per_video).sort_values("mAP")
    per_video.to_csv(R / "per_video_map.csv", index=False)
    print(f"\nper-video mAP: mean {per_video.mAP.mean():.3f}, min {per_video.mAP.min():.3f}, max {per_video.mAP.max():.3f}")
    print("hardest 5 videos:\n", per_video.head(5).to_string(index=False))

    # 4) picture grid: worst misses and worst false alarms per tool
    fig, axes = plt.subplots(len(TOOLS), 2 * K, figsize=(2 * K * 1.7, len(TOOLS) * 1.8))
    for k, tool in enumerate(TOOLS):
        present = np.where(y[:, k] == 1)[0]
        absent = np.where(y[:, k] == 0)[0]
        missed = pick(present[np.argsort(s[present, k])], videos, K)
        false_alarm = pick(absent[np.argsort(-s[absent, k])], videos, K)
        cells = [(i, "MISSED") for i in missed] + [(i, "FALSE ALARM") for i in false_alarm]
        for j, (i, kind) in enumerate(cells):
            ax = axes[k, j]
            with Image.open(f"data/frames/video{videos[i]:02d}/{seconds[i]:05d}.jpg") as img:
                ax.imshow(img.copy())
            ax.set_xticks([])
            ax.set_yticks([])
            on_screen = ", ".join(t for t, flag in zip(TOOLS, y[i]) if flag) or "no tool"
            ax.set_title(f"{kind}  v{videos[i]} {seconds[i]}s\non screen: {on_screen}", fontsize=5.5)
        axes[k, 0].set_ylabel(tool, fontsize=9)
    fig.suptitle(f"Worst errors per tool ({NAME}): {K} misses, then {K} false alarms", fontsize=10)
    fig.tight_layout()
    fig.savefig(R / "errors_grid.png", dpi=200)
    print("\nsaved results/errors_by_tool.csv, false_alarm_context.csv, per_video_map.csv, errors_grid.png")