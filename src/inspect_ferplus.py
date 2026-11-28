"""Steps 1.10-1.11: eyeball FER+ samples, check train/val/test duplicates, majority-class baseline."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["neutral", "happy", "surprise", "sad", "angry", "disgust", "fear"]

d = np.load(ROOT / "data/processed/ferplus_48.npz")
X, y, split = d["X"], d["y"], d["split"]

# 1.10a: 7x10 grid, one row per class
rng = np.random.default_rng(0)
fig, ax = plt.subplots(7, 10, figsize=(12, 9))
for c in range(7):
    idx = rng.choice(np.where((y == c) & (split == "Training"))[0], 10, replace=False)
    for j, i in enumerate(idx):
        ax[c, j].imshow(X[i], cmap="gray"); ax[c, j].axis("off")
    ax[c, 0].set_title(CLASSES[c], loc="left", fontsize=9)
out = ROOT / "results/figures/ferplus_samples.png"
fig.tight_layout(); fig.savefig(out, dpi=80); print("saved", out)

# 1.10b: duplicates across splits (exact pixel match)
h = np.array([hash(x.tobytes()) for x in X])
sets = {s: set(h[split == s]) for s in ["Training", "PublicTest", "PrivateTest"]}
inner = {s: int((split == s).sum() - len(sets[s])) for s in sets}
print("exact duplicates inside each split:", inner)
for a, b in [("Training", "PublicTest"), ("Training", "PrivateTest"), ("PublicTest", "PrivateTest")]:
    n = int(sum(hh in sets[a] for hh in h[split == b]))
    print(f"{b} images also found in {a}: {n}")

# 1.11: majority-class baseline
for s in ["PublicTest", "PrivateTest"]:
    ys = y[split == s]
    maj = np.bincount(y[split == "Training"]).argmax()
    print(f"{s}: always predicting '{CLASSES[maj]}' gives accuracy {np.mean(ys == maj):.4f}")
