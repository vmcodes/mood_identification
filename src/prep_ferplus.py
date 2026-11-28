"""Step 1.9: merge FER2013 pixels with FER+ crowd votes into one clean 7-class file.

Output: data/processed/ferplus_48.npz with X (N,48,48) uint8, y (N,), soft (N,7), split (N,)
Class order: 0 neutral, 1 happy, 2 surprise, 3 sad, 4 angry, 5 disgust, 6 fear.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["neutral", "happy", "surprise", "sad", "angry", "disgust", "fear"]
EMO_COLS = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear"]  # same order as CLASSES
OTHER_COLS = ["contempt", "unknown", "NF"]


def main():
    fer = pd.read_csv(ROOT / "data/raw/icml_face_data.csv")
    fer.columns = fer.columns.str.strip()
    new = pd.read_csv(ROOT / "data/raw/FERPlus/fer2013new.csv")
    new.columns = new.columns.str.strip()
    assert len(fer) == len(new) == 35887
    assert (fer["Usage"].values == new["Usage"].values).all(), "row order differs"

    votes7 = new[EMO_COLS].values.astype(float)
    all_votes = np.concatenate([votes7, new[OTHER_COLS].values.astype(float)], axis=1)

    top = all_votes.argmax(1)                     # winning column over all 10
    srt = np.sort(all_votes, axis=1)
    unique_winner = srt[:, -1] > srt[:, -2]       # no tie for first place
    keep = (top < 7) & unique_winner              # drop contempt/unknown/NF winners and ties

    X = np.stack([np.array(p.split(), dtype=np.uint8).reshape(48, 48) for p in fer["pixels"]])
    soft = votes7 / np.clip(votes7.sum(1, keepdims=True), 1, None)   # 7-class vote distribution
    split = np.array(fer["Usage"].tolist(), dtype="U16")   # fixed-width string: loads without allow_pickle

    # dup_in_train: a val/test image whose exact pixels also appear in the Training split (always False for Training rows)
    Xk, splitk = X[keep], split[keep]
    hashes = np.array([hash(x.tobytes()) for x in Xk])
    train_hashes = set(hashes[splitk == "Training"])
    dup_in_train = np.array([(s != "Training") and (h in train_hashes) for s, h in zip(splitk, hashes)])

    out = ROOT / "data/processed/ferplus_48.npz"
    np.savez_compressed(out, X=Xk, y=top[keep], soft=soft[keep], split=splitk, dup_in_train=dup_in_train)
    print("dup_in_train:", {s: int(dup_in_train[splitk == s].sum()) for s in ["PublicTest", "PrivateTest"]})

    print(f"kept {keep.sum()} of {len(keep)} (dropped {(~keep).sum()})")
    print(f"  dropped because winner not in 7 classes: {(top >= 7).sum()}, ties among the rest: {((top < 7) & ~unique_winner).sum()}")
    counts = pd.crosstab(pd.Series(split[keep], name="split"),
                         pd.Series(np.array(CLASSES)[top[keep]], name="class"))[CLASSES]
    counts["total"] = counts.sum(axis=1)
    print(counts.to_string())


if __name__ == "__main__":
    main()
