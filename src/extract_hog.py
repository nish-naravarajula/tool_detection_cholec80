from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from skimage.feature import hog

DATA_DIR = Path("data")
OUT = DATA_DIR / "features" / "hog_color.npy"
BINS = 32
HOG_DIM = 13 * 13 * 2 * 2 * 9  
COLOR_DIM = 3 * BINS            
DIM = HOG_DIM + COLOR_DIM     


def frame_features(path):
    bgr = cv2.imread(str(path))

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hog_vec = hog(gray, orientations=9, pixels_per_cell=(16, 16),
                  cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    ranges = [180, 256, 256]                    
    color = []
    for ch in range(3):
        h = cv2.calcHist([hsv], [ch], None, [BINS], [0, ranges[ch]]).ravel()
        color.append(h / h.sum())          
    color_vec = np.concatenate(color)

    return np.concatenate([hog_vec, color_vec])


def video_features(video_id, seconds):
    folder = DATA_DIR / "frames" / f"video{video_id:02d}"
    rows = [frame_features(folder / f"{s:05d}.jpg") for s in seconds]
    return video_id, np.stack(rows).astype(np.float16)


if __name__ == "__main__":
    labels = pd.read_csv(DATA_DIR / "labels.csv")
    groups = list(labels.groupby("video", sort=False))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(OUT, mode="w+", dtype=np.float16,
                                    shape=(len(labels), DIM))

    jobs = (delayed(video_features)(v, g.second.tolist()) for v, g in groups)
    results = Parallel(n_jobs=-1, return_as="generator")(jobs)

    for (v, g), (v_done, feats) in zip(groups, results):
        assert v == v_done and feats.shape == (len(g), DIM)
        out[g.index[0]: g.index[-1] + 1] = feats
        print(f"video{v:02d} done ({len(g)} frames)")

    out.flush()
    print("saved", out.shape)