import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve

TOOLS = ["Grasper", "Bipolar", "Hook", "Scissors", "Clipper", "Irrigator", "SpecimenBag"]


def smooth(probs, videos, window=5, causal=False):
    """Average each tool's probability over neighboring seconds, within each video."""
    df = pd.DataFrame(probs)
    smoothed = df.groupby(np.asarray(videos)).transform(
        lambda s: s.rolling(window, center=not causal, min_periods=1).mean()
    )
    return smoothed.to_numpy()


def choose_thresholds(y_true, probs):
    """For each tool, pick the probability cutoff that gives the best F1."""
    thresholds = np.zeros(len(TOOLS))
    for k in range(len(TOOLS)):
        precision, recall, cuts = precision_recall_curve(y_true[:, k], probs[:, k])
        f1 = 2 * precision * recall / (precision + recall + 1e-12)
        thresholds[k] = cuts[np.argmax(f1[:-1])]
    return thresholds


def evaluate(y_true, probs, thresholds=None):
    """Per-tool AP and F1, plus their averages (mAP, mean F1)."""
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    if thresholds is None:
        thresholds = np.full(len(TOOLS), 0.5)

    rows = []
    for k, tool in enumerate(TOOLS):
        has_positives = y_true[:, k].sum() > 0
        ap = average_precision_score(y_true[:, k], probs[:, k]) if has_positives else np.nan
        f1 = f1_score(y_true[:, k], probs[:, k] >= thresholds[k], zero_division=0)
        rows.append({"tool": tool, "AP": ap, "F1": f1, "threshold": thresholds[k],
                     "positives": int(y_true[:, k].sum())})

    table = pd.DataFrame(rows).set_index("tool")
    summary = {"mAP": np.nanmean(table.AP), "mean_F1": table.F1.mean()}
    return table, summary


if __name__ == "__main__":
    labels = pd.read_csv("data/labels.csv")
    test = labels[labels.split == "test"]
    y = test[TOOLS].to_numpy()

    rng = np.random.default_rng(0)
    checks = {
        "perfect": y.astype(float),
        "random": rng.random(y.shape),
        "noisy truth": np.clip(y + rng.normal(0, 0.4, y.shape), 0, 1),
    }
    for name, p in checks.items():
        table, summary = evaluate(y, p, choose_thresholds(y, p))
        print(f"\n== {name}: mAP {summary['mAP']:.3f}  mean F1 {summary['mean_F1']:.3f}")
        print(table.round(3))

    noisy = checks["noisy truth"]
    _, before = evaluate(y, noisy)
    _, after = evaluate(y, smooth(noisy, test.video))
    print(f"\nsmoothing: mAP {before['mAP']:.3f} -> {after['mAP']:.3f}")
