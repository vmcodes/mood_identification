"""Side-by-side check: FER+ (top block) vs converted RAF-DB (bottom block), 6 random faces per class each."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["neutral", "happy", "surprise", "sad", "angry", "disgust", "fear"]
fer = np.load(ROOT / "data/processed/ferplus_48.npz")
raf = np.load(ROOT / "data/processed/rafdb_48.npz")
rng = np.random.default_rng(1)

fig, ax = plt.subplots(7, 12, figsize=(14, 8.5))
for c in range(7):
    for k, (d, mask) in enumerate([(fer, fer["split"] == "PrivateTest"), (raf, raf["split"] == "test")]):
        idx = rng.choice(np.where(mask & (d["y"] == c))[0], 6, replace=False)
        for j, i in enumerate(idx):
            a = ax[c, k * 6 + j]; a.imshow(d["X"][i], cmap="gray", vmin=0, vmax=255); a.axis("off")
    ax[c, 0].set_title(CLASSES[c], loc="left", fontsize=9)
fig.suptitle("left 6 columns: FER+ test   |   right 6 columns: RAF-DB test (converted)")
fig.tight_layout()
out = ROOT / "results/figures/ferplus_vs_rafdb.png"
fig.savefig(out, dpi=75); print("saved", out)
print("mean pixel / std  FER+:", round(float(fer["X"].mean()), 1), round(float(fer["X"].std()), 1),
      " RAF-DB:", round(float(raf["X"].mean()), 1), round(float(raf["X"].std()), 1))
