"""Plot cross-validated mAP across each classifier's hyperparameter grid.

Uses the CV tables in results/. Grid points from earlier runs whose CV
tables were overwritten by grid extensions are taken from the run logs
(results/hog_log.txt, results/rbf_log.txt).
"""
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("results")
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID, AXIS = "#191919", "#666666", "#e5e5e5", "#bbbbbb"

# From logs: first LR grid on HOG (results/hog_log.txt) and first RBF grid (results/rbf_log.txt)
LR_HOG_EARLY = pd.DataFrame({"param": [3e-4, 1e-3, 3e-3, 1e-2, 1e-1, 1.0],
                             "cv_mAP": [0.334, 0.331, 0.327, 0.322, 0.311, 0.303],
                             "cv_std": [0.005, 0.004, 0.003, 0.003, 0.004, 0.005]})
RBF_EARLY = pd.DataFrame({"param": [0.1, 1.0], "cv_mAP": [0.518, 0.563], "cv_std": [0.016, 0.018]})


def cv(name, extra=None):
    df = pd.read_csv(R / f"{name}_cv.csv")
    if extra is not None:
        df = pd.concat([extra, df]).drop_duplicates("param", keep="last")
    return df.sort_values("param").reset_index(drop=True)


def line(ax, df, color, label, dashed=False, marker="o"):
    ax.plot(df.param, df.cv_mAP, color=color, linestyle="--" if dashed else "-", linewidth=2,
            marker=marker, markersize=6, label=label)
    ax.fill_between(df.param, df.cv_mAP - df.cv_std, df.cv_mAP + df.cv_std, color=color, alpha=0.12, linewidth=0)
    best = df.loc[df.cv_mAP.idxmax()]
    ax.plot(best.param, best.cv_mAP, marker="o", markersize=11, markerfacecolor="none",
            markeredgecolor=TEXT, markeredgewidth=1.2)


def style(ax, title, xlabel):
    ax.set_title(title, fontsize=10, color=TEXT)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.minorticks_off()


if __name__ == "__main__":
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))

    ax = axes[0]
    line(ax, cv("lr_resnet18"), BLUE, "LR, ResNet-18")
    line(ax, cv("svm_resnet18"), BLUE, "Linear SVM, ResNet-18", dashed=True, marker="s")
    line(ax, cv("lr_hog_color", LR_HOG_EARLY), ORANGE, "LR, HOG + colour")
    ax.set_xscale("log")
    ax.set_ylabel("CV mAP (5 folds)", color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=7.5, loc="center right")
    style(ax, "(a) Linear models: regularisation $C$", "$C$ (log scale)")

    ax = axes[1]
    line(ax, cv("rbf_resnet18", RBF_EARLY), BLUE, "RBF SVM, ResNet-18")
    ax.set_xscale("log")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    style(ax, "(b) RBF SVM: $C$", "$C$ (log scale)")

    ax = axes[2]
    line(ax, cv("rf_resnet18"), BLUE, "RF, ResNet-18")
    line(ax, cv("rf_hog_color"), ORANGE, "RF, HOG + colour")
    ax.set_xticks([10, 20, 30])
    ax.legend(frameon=False, fontsize=7.5, loc="center right")
    style(ax, "(c) Random forest: max depth", "max depth")

    fig.tight_layout()
    fig.savefig(R / "hparam_cv.png", dpi=200)
    print("saved results/hparam_cv.png")
