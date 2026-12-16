import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import TOOLS, evaluate, choose_thresholds, smooth
from train_classical import load, rounded, RESULTS_DIR


def make_model(C):
    svm = SVC(kernel="rbf", C=C, gamma="scale", class_weight="balanced", cache_size=1000)
    return make_pipeline(StandardScaler(), OneVsRestClassifier(svm, n_jobs=-1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--every", type=int, default=10)
    parser.add_argument("--grid", type=float, nargs="+", default=[0.1, 1.0, 10.0])
    args = parser.parse_args()

    labels, X_all = load("resnet18")
    train = labels[labels.split == "train"]
    test = labels[labels.split == "test"]
    X_train = np.asarray(X_all[train.index], dtype=np.float32)
    X_test = np.asarray(X_all[test.index], dtype=np.float32)
    y_train = train[TOOLS].to_numpy()
    y_test = test[TOOLS].to_numpy()
    fold_ids = train.fold.to_numpy()

    sub = train.second.to_numpy() % args.every == 0
    print(f"training on {sub.sum()} of {len(sub)} train frames (every {args.every}th second)")

    cv_rows = []
    best = None
    for C in args.grid:
        start = time.time()
        oof = np.zeros(y_train.shape)
        fold_maps = []
        for f in range(5):
            tr = (fold_ids != f) & sub
            va = fold_ids == f
            model = make_model(C).fit(X_train[tr], y_train[tr])
            oof[va] = model.decision_function(X_train[va])
            fold_maps.append(evaluate(y_train[va], oof[va])[1]["mAP"])
        mean_map = float(np.mean(fold_maps))
        cv_rows.append({"param": C, "cv_mAP": mean_map, "cv_std": float(np.std(fold_maps))})
        print(f"C={C}: CV mAP {mean_map:.3f} +/- {np.std(fold_maps):.3f}  ({time.time() - start:.0f}s)")
        if best is None or mean_map > best[1]:
            best = (C, mean_map, oof.copy())

    best_C, best_cv, oof = best
    print(f"\nbest C: {best_C}")

    thr_raw = choose_thresholds(y_train, oof)
    thr_smooth = choose_thresholds(y_train, smooth(oof, train.video))

    model = make_model(best_C).fit(X_train[sub], y_train[sub])
    test_scores = model.decision_function(X_test)
    table_raw, sum_raw = evaluate(y_test, test_scores, thr_raw)
    table_smooth, sum_smooth = evaluate(y_test, smooth(test_scores, test.video), thr_smooth)

    print("\nTEST (raw):     ", rounded(sum_raw))
    print("TEST (smoothed):", rounded(sum_smooth))
    print(table_smooth.round(3))

    name = "rbf_resnet18"
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(cv_rows).to_csv(RESULTS_DIR / f"{name}_cv.csv", index=False)
    table_raw.join(table_smooth.add_suffix("_smoothed")).to_csv(RESULTS_DIR / f"{name}_test.csv")
    with open(RESULTS_DIR / f"{name}.json", "w") as fh:
        json.dump({"model": "rbf_svm", "features": "resnet18", "every": args.every,
                   "train_frames": int(sub.sum()), "best_param": best_C, "cv_mAP": round(best_cv, 3),
                   "test_raw": rounded(sum_raw), "test_smoothed": rounded(sum_smooth)}, fh, indent=2)
    np.save(RESULTS_DIR / f"{name}_oof.npy", oof)
    np.save(RESULTS_DIR / f"{name}_test_scores.npy", test_scores)
    print(f"\nsaved results/{name}*")