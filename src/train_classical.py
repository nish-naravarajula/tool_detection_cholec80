import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import TOOLS, evaluate, choose_thresholds, smooth

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")

GRIDS = {
    "lr": [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.1, 1.0], 
    "svm": [0.00001, 0.00003, 0.0001, 0.0003, 0.001],                     
    "rf": [10, 20, 30],                                
}


def make_model(name, param, jobs=-1):
    if name == "lr":
        clf = LogisticRegression(C=param, class_weight="balanced", max_iter=2000)
    elif name == "svm":
        clf = LinearSVC(C=param, class_weight="balanced", max_iter=5000)
    elif name == "rf":
        clf = RandomForestClassifier(n_estimators=100, max_depth=param, max_features="sqrt",
                                     class_weight="balanced_subsample", n_jobs=-1, random_state=0)
        jobs = 1
    else:
        raise ValueError(f"unknown model {name}")
    return make_pipeline(StandardScaler(), OneVsRestClassifier(clf, n_jobs=jobs))


def scores(model, X):
    """Probabilities if the model has them (LR, RF), otherwise SVM decision scores."""
    try:
        return model.predict_proba(X)
    except AttributeError:
        return model.decision_function(X)


def load(features):
    labels = pd.read_csv(DATA_DIR / "labels.csv")
    folds = pd.read_csv("splits/folds.csv")
    labels = labels.merge(folds, on="video", how="left")  
    X = np.load(DATA_DIR / "features" / f"{features}.npy", mmap_mode="r")
    return labels, X


def rounded(summary):
    return {k: round(float(v), 3) for k, v in summary.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="lr", choices=list(GRIDS))
    parser.add_argument("--features", default="resnet18", choices=["resnet18", "hog_color"])
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--grid", type=float, nargs="+", default=None)
    args = parser.parse_args()
    grid = args.grid or GRIDS[args.model]
    if args.model == "rf":
        grid = [int(g) for g in grid]

    labels, X_all = load(args.features)
    train = labels[labels.split == "train"]
    test = labels[labels.split == "test"]
    X_train = np.asarray(X_all[train.index], dtype=np.float32)
    X_test = np.asarray(X_all[test.index], dtype=np.float32)
    y_train = train[TOOLS].to_numpy()
    y_test = test[TOOLS].to_numpy()
    fold_ids = train.fold.to_numpy()

    cv_rows = []
    best = None
    for param in grid:
        start = time.time()
        oof = np.zeros(y_train.shape)
        fold_maps = []
        for f in range(5):
            tr, va = fold_ids != f, fold_ids == f
            model = make_model(args.model, param, args.jobs).fit(X_train[tr], y_train[tr])
            oof[va] = scores(model, X_train[va])
            fold_maps.append(evaluate(y_train[va], oof[va])[1]["mAP"])
        mean_map = float(np.mean(fold_maps))
        cv_rows.append({"param": param, "cv_mAP": mean_map, "cv_std": float(np.std(fold_maps))})
        print(f"param={param}: CV mAP {mean_map:.3f} +/- {np.std(fold_maps):.3f}  ({time.time() - start:.0f}s)")
        if best is None or mean_map > best[1]:
            best = (param, mean_map, oof.copy())

    best_param, best_cv, oof = best
    print(f"\nbest param: {best_param}")

    thr_raw = choose_thresholds(y_train, oof)
    thr_smooth = choose_thresholds(y_train, smooth(oof, train.video))

    model = make_model(args.model, best_param, args.jobs).fit(X_train, y_train)
    test_scores = scores(model, X_test)
    table_raw, sum_raw = evaluate(y_test, test_scores, thr_raw)
    table_smooth, sum_smooth = evaluate(y_test, smooth(test_scores, test.video), thr_smooth)

    print("\nTEST (raw):     ", rounded(sum_raw))
    print("TEST (smoothed):", rounded(sum_smooth))
    print(table_smooth.round(3))

    name = f"{args.model}_{args.features}"
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(cv_rows).to_csv(RESULTS_DIR / f"{name}_cv.csv", index=False)
    table_raw.join(table_smooth, rsuffix="_smoothed").to_csv(RESULTS_DIR / f"{name}_test.csv")
    json.dump({"model": args.model, "features": args.features, "best_param": best_param,
               "cv_mAP": best_cv, "test_raw": rounded(sum_raw), "test_smoothed": rounded(sum_smooth)},
              open(RESULTS_DIR / f"{name}.json", "w"), indent=2)
    np.save(RESULTS_DIR / f"{name}_oof.npy", oof.astype(np.float32))
    np.save(RESULTS_DIR / f"{name}_test_scores.npy", test_scores.astype(np.float32))
    print(f"\nsaved results/{name}*")