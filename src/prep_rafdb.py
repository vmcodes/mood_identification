"""Step 1.14: convert RAF-DB (Kaggle copy) to 48x48 grayscale, same format and class order as FER+.

Output: data/processed/rafdb_48.npz with X (N,48,48) uint8, y (N,), split (N,) in {"train","test"}.
RAF-DB folder numbers 1..7 = surprise, fear, disgust, happy, sad, anger, neutral (verified by eye).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAF = ROOT / "data/raw/rafdb"
CLASSES = ["neutral", "happy", "surprise", "sad", "angry", "disgust", "fear"]
RAF_TO_PROJECT = {1: 2, 2: 6, 3: 5, 4: 1, 5: 3, 6: 4, 7: 0}


def to_48_gray(path):
    im = Image.open(path).convert("L")
    im = im.resize((48, 48), Image.BOX)       # area averaging: same blur level as FER+
    return np.array(im, dtype=np.uint8)


def main():
    X, y, split = [], [], []
    for sp in ["train", "test"]:
        csv = pd.read_csv(RAF / f"{sp}_labels.csv").set_index("image")["label"]
        for folder in sorted((RAF / "DATASET" / sp).iterdir()):
            raf_label = int(folder.name)
            for f in sorted(folder.glob("*.jpg")):
                assert csv[f.name] == raf_label, f"csv/folder label mismatch for {f.name}"
                X.append(to_48_gray(f)); y.append(RAF_TO_PROJECT[raf_label]); split.append(sp)
    X, y, split = np.stack(X), np.array(y), np.array(split, dtype="U8")
    np.savez_compressed(ROOT / "data/processed/rafdb_48.npz", X=X, y=y, split=split)

    print("saved", X.shape)
    counts = pd.crosstab(pd.Series(split, name="split"), pd.Series(np.array(CLASSES)[y], name="class"))[CLASSES]
    counts["total"] = counts.sum(axis=1)
    print(counts.to_string())


if __name__ == "__main__":
    main()
