"""Step 1.13: datasets, augmentation and loaders for FER+ (train/val/test) and RAF-DB (cross-dataset test).

Every sample is a 48x48 grayscale uint8 face. Pipeline (same ops as the plan):
  train: flip / shift (+-4 px) / rotate (+-10 deg) / brightness+contrast -> resize 64x64 -> normalize (mean 0.5, std 0.5)
  eval : resize 64x64 -> normalize
channels=3 copies the gray channel three times (torchvision models); channels=1 keeps it (Mini-Xception).

Main path (`make_loaders`): the whole dataset lives on the GPU and each batch is augmented there (fast).
Reference path (`make_loaders_cpu`): the same pipeline with torchvision transforms on the CPU (slow, ~17 s/epoch);
kept to cross-check the GPU path.
"""
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.v2 as T
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["neutral", "happy", "surprise", "sad", "angry", "disgust", "fear"]
IMG_SIZE = 64


# ---------------------------------------------------------------- raw arrays
def _load_arrays():
    """dict name -> dict(X uint8 (N,48,48), y, soft (N,7) float32, dup_in_train or None)."""
    fer = np.load(ROOT / "data/processed/ferplus_48.npz")
    raf = np.load(ROOT / "data/processed/rafdb_48.npz")
    s = fer["split"]

    def pick(d, m, dup=False):
        soft = d["soft"][m] if "soft" in d.files else np.eye(7, dtype=np.float32)[d["y"][m]]
        return dict(X=d["X"][m], y=d["y"][m], soft=soft.astype(np.float32),
                    dup_in_train=d["dup_in_train"][m] if dup else None)

    if os.environ.get("P1_DIRECTION") == "reverse":
        # Reverse direction (extra 5): train on RAF-DB, test on RAF-DB (same dataset) and FER+ PrivateTest (unseen, zero-shot).
        # Validation = a fixed stratified 10% of RAF-DB's train split (same images for every run); RAF-DB test is never used for selection.
        # Split names stay the same so the rest of the code runs unchanged: 'test_rafdb' is now the in-dataset test, 'test_ferplus' the unseen one.
        rs, ry = raf["split"], raf["y"]
        tr_idx = np.where(rs == "train")[0]
        rng = np.random.default_rng(12345)
        val_idx = np.concatenate([rng.choice(tr_idx[ry[tr_idx] == k], int(round(0.1 * (ry[tr_idx] == k).sum())), replace=False) for k in range(7)])
        is_val = np.zeros(len(ry), bool); is_val[val_idx] = True
        return {
            "train": pick(raf, (rs == "train") & ~is_val),
            "val": pick(raf, is_val),
            "test_ferplus": pick(fer, s == "PrivateTest"),
            "test_rafdb": pick(raf, rs == "test"),
        }
    return {
        "train": pick(fer, s == "Training"),
        "val": pick(fer, s == "PublicTest", dup=True),
        "test_ferplus": pick(fer, s == "PrivateTest", dup=True),
        "test_rafdb": pick(raf, raf["split"] == "test"),
    }


# ---------------------------------------------------------------- GPU path
def _finish(x, channels):
    """(B,1,48,48) float in [0,1] -> resize 64x64 -> normalize -> optional 3 channels."""
    x = F.interpolate(x, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False, antialias=True)
    x = (x - 0.5) / 0.5
    return x.expand(-1, 3, -1, -1).contiguous() if channels == 3 else x


def gpu_augment(x, gen):
    """x: (B,1,48,48) float in [0,1] on GPU. Random flip, rotation +-10 deg, shift +-4 px, brightness/contrast +-20%."""
    B, dev = x.shape[0], x.device
    u = lambda lo, hi: torch.empty(B, device=dev).uniform_(lo, hi, generator=gen)
    flip = torch.rand(B, device=dev, generator=gen) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)

    ang = u(-10, 10) * math.pi / 180
    tx, ty = u(-4, 4) / 24, u(-4, 4) / 24            # 4 px of a 48 px image = 4/24 in [-1,1] grid units
    c, s = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([torch.stack([c, -s, tx], 1), torch.stack([s, c, ty], 1)], 1)   # (B,2,3)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    if os.environ.get("P1_AUG") == "wide":
        # Extra 7, Part B: much wider contrast / brightness / blur range than the standard +-20% (stress-test darkening x0.3 stays outside the range)
        sig = torch.tensor([0.5, 0.8, 1.2], device=dev)
        choice = torch.randint(1, 4, (B,), device=dev, generator=gen)          # sigma index 1..3
        choice = torch.where(torch.rand(B, device=dev, generator=gen) < 0.5, torch.zeros_like(choice), choice)   # no blur with probability 0.5
        out = x
        for k in range(3):
            r = 3; ax = torch.arange(-r, r + 1, device=dev, dtype=x.dtype)
            g = torch.exp(-ax ** 2 / (2 * sig[k] ** 2)); g = g / g.sum()
            xb = F.conv2d(F.pad(x, (r, r, r, r), mode="reflect"), (g[:, None] * g[None, :])[None, None])
            out = torch.where((choice == k + 1)[:, None, None, None], xb, out)
        x = out * u(0.5, 1.3)[:, None, None, None]                              # brightness gain
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - m) * u(0.6, 1.4)[:, None, None, None] + m                      # contrast
        return x.clamp(0, 1)
    x = x * u(0.8, 1.2)[:, None, None, None]                                  # brightness
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - m) * u(0.8, 1.2)[:, None, None, None] + m                        # contrast
    return x.clamp(0, 1)


class GPULoader:
    """Iterates (images, labels, soft_labels) already on the GPU. Whole split is stored on the device."""

    def __init__(self, arrs, batch_size, channels, train, seed, device):
        self.X = torch.from_numpy(arrs["X"]).to(device)                      # uint8 (N,48,48)
        self.y = torch.from_numpy(arrs["y"]).long().to(device)
        self.soft = torch.from_numpy(arrs["soft"]).to(device)
        self.dup_in_train = arrs["dup_in_train"]                              # numpy bool or None (FER+ val/test only)
        self.bs, self.ch, self.train, self.device = batch_size, channels, train, device
        self.cpu_gen = torch.Generator().manual_seed(seed)
        self.gpu_gen = torch.Generator(device=device).manual_seed(seed)

    def __len__(self):                       # number of batches
        n = len(self.y)
        return n // self.bs if self.train else math.ceil(n / self.bs)

    @property
    def n(self):
        return len(self.y)

    def __iter__(self):
        N = len(self.y)
        order = torch.randperm(N, generator=self.cpu_gen).to(self.device) if self.train else torch.arange(N, device=self.device)
        for b in range(len(self)):
            idx = order[b * self.bs:(b + 1) * self.bs]
            x = self.X[idx].float().div_(255).unsqueeze(1)
            if self.train:
                x = gpu_augment(x, self.gpu_gen)
            yield _finish(x, self.ch), self.y[idx], self.soft[idx]


def make_loaders(batch_size=128, seed=0, channels=3, device="cuda"):
    """Dict of GPULoaders: train (shuffled, augmented, drop_last), val, test_ferplus, test_rafdb."""
    torch.manual_seed(seed)
    A = _load_arrays()
    return {k: GPULoader(A[k], batch_size, channels, k == "train", seed, device) for k in A}


# ---------------------------------------------------------------- CPU reference path
def build_transform(train, channels):
    ops = [T.ToImage(), T.ToDtype(torch.float32, scale=True)]
    if train:
        ops += [T.RandomHorizontalFlip(), T.RandomAffine(degrees=10, translate=(4 / 48, 4 / 48)),
                T.ColorJitter(brightness=0.2, contrast=0.2)]
    ops += [T.Resize((IMG_SIZE, IMG_SIZE), antialias=True), T.Normalize([0.5], [0.5])]
    if channels == 3:
        ops.append(T.Grayscale(num_output_channels=3))
    return T.Compose(ops)


class FaceDataset(Dataset):
    def __init__(self, arrs, transform):
        self.X, self.y, self.soft, self.transform = arrs["X"], arrs["y"], arrs["soft"], transform
        self.dup_in_train = arrs["dup_in_train"]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.transform(self.X[i]), int(self.y[i]), torch.from_numpy(self.soft[i])


def make_loaders_cpu(batch_size=128, seed=0, channels=3, num_workers=0):
    torch.manual_seed(seed)
    A = _load_arrays()
    g = torch.Generator().manual_seed(seed)
    out = {}
    for k, a in A.items():
        ds = FaceDataset(a, build_transform(k == "train", channels))
        out[k] = DataLoader(ds, batch_size=batch_size, shuffle=(k == "train"), drop_last=(k == "train"),
                            generator=g if k == "train" else None, num_workers=num_workers)
    return out


# ---------------------------------------------------------------- self-checks (Step 1.13)
if __name__ == "__main__":
    import time

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for ch in (3, 1):
        L = make_loaders(128, seed=0, channels=ch)
        x, y, soft = next(iter(L["train"]))
        print(f"channels={ch}: batch {tuple(x.shape)} on {x.device}, labels {y.min().item()}..{y.max().item()}, "
              f"soft rows sum to 1: {torch.allclose(soft.sum(1), torch.ones(len(soft), device=x.device), atol=1e-5)}, "
              f"pixel range [{x.min():.2f}, {x.max():.2f}]")
        if ch == 3:
            print("  3 channels identical:", bool((x[:, 0] == x[:, 1]).all() and (x[:, 1] == x[:, 2]).all()))
    for k, l in L.items():
        print(f"{k:13s} {l.n:6d} images, {len(l):4d} batches")

    # eval path must match the CPU reference pipeline
    Lg, Lc = make_loaders(128, 0, 3), make_loaders_cpu(128, 0, 3)
    xg = next(iter(Lg["val"]))[0].cpu(); xc = next(iter(Lc["val"]))[0]
    print(f"eval pipeline GPU vs CPU: max abs diff {float((xg - xc).abs().max()):.4f}, mean {float((xg - xc).abs().mean()):.5f}")

    # augmentation statistics should be close to the CPU reference augmentation
    ag = torch.cat([b[0].cpu() for _, b in zip(range(40), Lg["train"])])
    ac = torch.cat([b[0] for _, b in zip(range(40), Lc["train"])])
    print(f"train batch stats GPU mean {ag.mean():.3f} std {ag.std():.3f} | CPU mean {ac.mean():.3f} std {ac.std():.3f}")

    # speed
    torch.cuda.synchronize(); t = time.time(); n = 0
    for x, _, _ in Lg["train"]:
        n += len(x)
    torch.cuda.synchronize()
    print(f"one train epoch, GPU augmentation: {time.time() - t:.2f}s for {n} images")

    # reproducibility: same seed -> same first batch
    a = next(iter(make_loaders(128, 5, 3)["train"]))[0]; b = next(iter(make_loaders(128, 5, 3)["train"]))[0]
    print("same seed gives identical batch:", bool(torch.equal(a, b)))

    x, y, _ = next(iter(make_loaders(16, 0, 1)["train"]))
    fig, ax = plt.subplots(2, 8, figsize=(14, 4))
    for a, im, lab in zip(ax.ravel(), x.cpu(), y.cpu()):
        a.imshow(im[0], cmap="gray", vmin=-1, vmax=1); a.set_title(CLASSES[lab], fontsize=8); a.axis("off")
    out = ROOT / "results/figures/augmented_batch.png"
    fig.tight_layout(); fig.savefig(out, dpi=70); print("saved", out)
