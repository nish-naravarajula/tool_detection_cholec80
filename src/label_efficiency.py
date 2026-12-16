import sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import TOOLS, evaluate, smooth
from train_classical import load, make_model, scores, RESULTS_DIR

SIZES = [2, 5, 10, 20, 40]
REPEATS = 3
C = 0.001


if __name__ == "__main__":
    labels, X_all = load("resnet18")
    train = labels[labels.split == "train"]
    test = labels[labels.split == "test"]
    X_train = np.asarray(X_all[train.index], dtype=np.float32)
    X_test = np.asarray(X_all[test.index], dtype=np.float32)
    y_train = train[TOOLS].to_numpy()
    y_test = test[TOOLS].to_numpy()
    train_videos = np.array(sorted(train.video.unique()))
    rng = np.random.default_rng(42)

    rows = []
    for n in SIZES:
        repeats = 1 if n == len(train_videos) else REPEATS
        for r in range(repeats):
            chosen = rng.choice(train_videos, size=n, replace=False)
            mask = train.video.isin(chosen).to_numpy()
            start = time.time()
            model = make_model("lr", C).fit(X_train[mask], y_train[mask])
            test_scores = scores(model, X_test)
            _, raw = evaluate(y_test, test_scores)
            table, smoothed = evaluate(y_test, smooth(test_scores, test.video))
            row = {"videos": n, "repeat": r, "frames": int(mask.sum()),
                   "mAP_raw": raw["mAP"], "mAP_smoothed": smoothed["mAP"]}
            row.update({f"AP_{t}": table.loc[t, "AP"] for t in TOOLS})
            rows.append(row)
            print(f"{n:>2} videos, repeat {r}: {mask.sum():>6} frames, "
                  f"mAP {smoothed['mAP']:.3f} smoothed  ({time.time() - start:.0f}s)", flush=True)

    runs = pd.DataFrame(rows)
    summary = runs.drop(columns="repeat").groupby("videos").agg(["mean", "std"]).round(3)
    RESULTS_DIR.mkdir(exist_ok=True)
    runs.to_csv(RESULTS_DIR / "label_efficiency_runs.csv", index=False)
    summary.to_csv(RESULTS_DIR / "label_efficiency.csv")
    print("\n", summary[["mAP_raw", "mAP_smoothed"]])
    print("\nper-tool AP (mean):\n", summary[[f"AP_{t}" for t in TOOLS]].xs("mean", axis=1, level=1))

    mean = summary[("mAP_smoothed", "mean")]
    std = summary[("mAP_smoothed", "std")].fillna(0)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(mean.index, mean.values, yerr=std.values, color="#257de0", linewidth=2,
                marker="o", markersize=8, capsize=4, elinewidth=1.5)
    for x, y in zip(mean.index, mean.values):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 10),
                    ha="center", fontsize=9, color="#191919")
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_ylim(mean.min() - 0.04, mean.max() + 0.04)
    ax.set_xticks(SIZES)
    ax.set_xticklabels([str(s) for s in SIZES])
    ax.set_xlabel("Number of training videos", color="#666666")
    ax.set_ylabel("Test mAP (smoothed)", color="#666666")
    ax.set_title("Label efficiency: logistic regression on ResNet-18 features", fontsize=11, color="#191919")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors="#666666")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "label_efficiency.png", dpi=200)
    print(f"\nsaved results/label_efficiency*")