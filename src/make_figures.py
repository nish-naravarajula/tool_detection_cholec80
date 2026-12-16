import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import TOOLS

R = Path("results")
MODELS = [("cnn", "Fine-tuned CNN"), ("rbf", "RBF SVM"), ("svm", "Linear SVM"),
          ("lr", "Logistic regression"), ("rf", "Random forest")]
FEATURES = [("resnet18", "ResNet-18"), ("hog_color", "HOG + color")]
COLORS = {"resnet18": "#257de0", "hog_color": "#f47230"}
TEXT, MUTED, GRID, AXIS = "#191919", "#666666", "#e5e5e5", "#bbbbbb"


def style(ax, grid_axis):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED)


if __name__ == "__main__":
    labels = pd.read_csv("data/labels.csv")
    test = labels[labels.split == "test"]
    prevalence = test[TOOLS].mean()
    random_map = float(prevalence.mean())

    # 1) summary table of every model that has results
    rows = []
    for m, mname in MODELS:
        for f, fname in FEATURES:
            path = R / f"{m}_{f}.json"
            if not path.exists():
                continue
            d = json.loads(path.read_text())
            rows.append({"model": mname, "features": fname,
                         "best_param": d.get("best_param", d.get("best_epoch")),
                         "cv_mAP": round(d.get("cv_mAP", d.get("val_mAP", np.nan)), 3),
                         "test_mAP_raw": d["test_raw"]["mAP"],
                         "test_mAP_smoothed": d["test_smoothed"]["mAP"],
                         "test_F1_smoothed": d["test_smoothed"]["mean_F1"]})
    summary = pd.DataFrame(rows)
    summary.to_csv(R / "summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"\nrandom-guess mAP on test: {random_map:.3f}")

    # 2) per-tool AP for every model
    per_tool = {}
    for m, mname in MODELS:
        for f, fname in FEATURES:
            path = R / f"{m}_{f}_test.csv"
            if path.exists():
                per_tool[f"{mname} ({fname})"] = pd.read_csv(path, index_col="tool")["AP_smoothed"]
    per_tool = pd.DataFrame(per_tool).loc[TOOLS].round(3)
    per_tool.insert(0, "prevalence", prevalence.round(3))
    per_tool.to_csv(R / "per_tool_ap.csv")
    print("\n", per_tool.T.to_string())

    # Figure 1: model comparison
    order = [n for _, n in MODELS if n in set(summary.model)]
    piv = summary.pivot(index="model", columns="features", values="test_mAP_smoothed").reindex(order)
    fig, ax = plt.subplots(figsize=(7, 0.8 * len(order) + 1.2))
    y = np.arange(len(order))
    h = 0.38
    for j, (f, fname) in enumerate(FEATURES):
        vals = piv[fname].to_numpy() if fname in piv else np.full(len(order), np.nan)
        pos = y + (j - 0.5) * h
        ax.barh(pos, np.nan_to_num(vals), height=h - 0.04, color=COLORS[f], label=fname)
        for p, v in zip(pos, vals):
            missing = np.isnan(v)
            ax.text((0 if missing else v) + 0.008, p, "not run" if missing else f"{v:.3f}",
                    va="center", fontsize=9, color=MUTED if missing else TEXT)
    ax.axvline(random_map, color=MUTED, linestyle="--", linewidth=1)
    ax.text(random_map + 0.005, len(order) - 0.45, "random guess", fontsize=8, color=MUTED)
    ax.set_yticks(y, order, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, max(0.75, np.nanmax(piv.to_numpy()) + 0.08))
    ax.set_xlabel("Test mAP (smoothed)", color=MUTED)
    ax.set_title("Tool detection: models and features compared", fontsize=11, color=TEXT)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    style(ax, "x")
    fig.tight_layout()
    fig.savefig(R / "model_comparison.png", dpi=200)

    # Figure 2: per-tool AP, best ResNet model vs best HOG model
    best = {}
    for f, fname in FEATURES:
        sub = summary[summary.features == fname]
        if len(sub):
            top = sub.loc[sub.test_mAP_smoothed.idxmax(), "model"]
            best[f] = f"{top} ({fname})"
    tool_order = prevalence.sort_values(ascending=False).index
    x = np.arange(len(tool_order))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for j, (f, col) in enumerate(best.items()):
        vals = per_tool.loc[tool_order, col].to_numpy()
        xs = x + (j - 0.5) * w
        ax.bar(xs, vals, width=w - 0.04, color=COLORS[f], label=col)
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, [f"{t}\n{prevalence[t]:.0%} of frames" for t in tool_order], fontsize=8, color=TEXT)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Test AP (smoothed)", color=MUTED)
    ax.set_title("Per-tool AP: common tools are easy, rare tools are hard", fontsize=11, color=TEXT)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    style(ax, "y")
    fig.tight_layout()
    fig.savefig(R / "per_tool_ap.png", dpi=200)

    print("\nsaved results/summary.csv, per_tool_ap.csv, model_comparison.png, per_tool_ap.png")