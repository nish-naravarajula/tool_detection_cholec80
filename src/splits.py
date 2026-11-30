from pathlib import Path
import numpy as np
import pandas as pd

N_FOLDS = 5
SEED = 42
OUT = Path("splits") / "folds.csv"

def make_folds():
    videos = np.arange(1, 41) 
    rng = np.random.default_rng(SEED)
    rng.shuffle(videos)

    folds = []
    for i, v in enumerate(videos):
        folds.append({"video": int(v), "fold": i%5})
    return pd.DataFrame(folds).sort_values("video")

if __name__ == "__main__":
    folds = make_folds()
    OUT.parent.mkdir(exist_ok=True)
    folds.to_csv(OUT, index=False)

    labels = pd.read_csv("data/labels.csv")
    merged = labels.merge(folds, on="video")
    print(folds.groupby("fold").video.apply(list))
    print(merged.groupby("fold").size())
    assert merged.video.max() <= 40