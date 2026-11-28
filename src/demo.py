"""DEMO 1: the same face through the original and the compressed models (live, CPU, no GPU needed).

It reuses the exact preprocessing of the experiments (quantize.prep = grayscale 48x48 -> /255 -> bilinear 64x64 -> (x-0.5)/0.5)
and the trained ONNX models already in runs/ (seed 0). Nothing is trained or changed here.

Modes
  1. default            one emotion: a random FER+ test face and a random RAF-DB test face of that emotion, predicted by every model
                        python src/demo.py --emotion happy
  2. --per-emotion N    N random test faces per emotion per dataset: % correct per model (shows surprise/disgust/fear collapsing on RAF-DB)
                        python src/demo.py --per-emotion 20

Options: --seed S (which random faces), --show (open the saved figure), --no-latency (skip the quick timing).
Latency here is a quick live measurement (1 thread, batch 1, 20 warm-up + 200 runs): fine for a demo, not the idle-machine numbers of the report.
"""
import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort

from data import CLASSES, ROOT, _load_arrays
from evaluate import softmax
from profiling import file_size_mb, latency_ms
from quantize import model_channels, prep

# (label shown, short name, run folder, INT8 sub-folder or None)
MODELS = [
    ("ResNet-18 FP32 (baseline)", "R18", "resnet18_base_s0", None),
    ("ResNet-18 pruned 50% + KD, FP32", "R18-pruned", "resnet18_p50skip_kd_s0", None),
    ("Pipeline A: pruned 50% + KD + INT8", "PipeA", "resnet18_p50skip_kd_s0", "int8_pc_minmax_n300_c0"),
    ("MobileNetV2 FP32 (baseline)", "MbV2", "mbv2_base_s0", None),
    ("MobileNetV2 INT8 per-tensor (plain)", "MbV2-pt", "mbv2_base_s0", "int8_pt_minmax_n300_c0"),
    ("MobileNetV2 INT8 per-tensor + our recipe", "MbV2-pt+rec", "m6_AB_s0", "int8_pt_minmax_n300_c0"),
    ("Mini-Xception FP32 (baseline)", "MiniX", "mini_xception_base_s0", None),
]


class Loaded:
    def __init__(self, label, short, run_name, sub, with_latency):
        run = ROOT / "runs" / run_name
        self.label, self.short = label, short
        self.path = run / (f"{sub}/model_int8.onnx" if sub else "model.onnx")
        self.channels, _ = model_channels(run)
        so = ort.SessionOptions(); so.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(str(self.path), so, providers=["CPUExecutionProvider"])
        self.input = self.sess.get_inputs()[0].name
        self.size_mb = file_size_mb(self.path)
        self.lat = latency_ms(self.path, (1, self.channels, 64, 64), warmup=20, runs=200)[0] if with_latency else float("nan")

    def predict(self, X48):
        """X48: uint8 (N,48,48) -> probabilities (N,7), one image at a time (the models were exported with batch 1)."""
        x = prep(X48, self.channels)
        lg = np.concatenate([self.sess.run(None, {self.input: x[i:i + 1]})[0] for i in range(len(x))]).astype(np.float32)
        return softmax(lg)


def load_all(with_latency):
    models = []
    for label, short, run, sub in MODELS:
        print(f"loading {label} ...")
        models.append(Loaded(label, short, run, sub, with_latency))
    return models


def header(models):
    print("\nModel".ljust(46), "size MB".rjust(9), "latency ms".rjust(11))
    for m in models:
        lat = f"{m.lat:.2f}" if m.lat == m.lat else "-"
        print(m.label.ljust(45), f"{m.size_mb:9.2f}", lat.rjust(11))


def one_emotion(models, data, emotion, seed, show):
    rng = np.random.default_rng(seed)
    cls = CLASSES.index(emotion)
    picks = {}
    for sp, name in [("test_ferplus", "FER+ test (same dataset)"), ("test_rafdb", "RAF-DB test (unseen dataset)")]:
        idx = np.where(data[sp]["y"] == cls)[0]
        i = int(rng.choice(idx))
        picks[name] = (data[sp]["X"][i], i)
        print(f"{name}: image index {i} (true emotion: {emotion})")

    results = {}
    for name, (img, _) in picks.items():
        results[name] = [m.predict(img[None])[0] for m in models]

    print("\nPredictions (confidence in brackets); [OK] = correct, [XX] = wrong")
    for name in picks:
        print(f"\n--- {name} ---")
        for m, p in zip(models, results[name]):
            k = int(p.argmax())
            print(f"  {'[OK]' if k == cls else '[XX]'} {m.label.ljust(44)} -> {CLASSES[k].ljust(8)} ({100 * p[k]:5.1f}%)   p(true class) = {100 * p[cls]:5.1f}%")

    # figure: two images on top, predictions below
    fig = plt.figure(figsize=(12, 2.4 + 0.42 * len(models)))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.2, 0.42 * len(models)], hspace=0.12)
    for c, (name, (img, i)) in enumerate(picks.items()):
        ax = fig.add_subplot(gs[0, c]); ax.imshow(img, cmap="gray", interpolation="nearest"); ax.axis("off")
        ax.set_title(f"{name}\ntrue emotion: {emotion}", fontsize=10)
        at = fig.add_subplot(gs[1, c]); at.axis("off"); at.set_xlim(0, 1); at.set_ylim(0, len(models))
        for r, (m, p) in enumerate(zip(models, results[name])):
            k = int(p.argmax()); ok = k == cls
            at.text(0.0, len(models) - r - 0.5, m.short, va="center", fontsize=9, family="monospace")
            at.text(0.36, len(models) - r - 0.5, f"{CLASSES[k]} {100 * p[k]:.0f}%", va="center", fontsize=9,
                    color="#1a7f37" if ok else "#c62828", weight="bold")
            at.text(0.78, len(models) - r - 0.5, f"p(true)={100 * p[cls]:.0f}%", va="center", fontsize=8, color="#555")
    out = ROOT / "results/figures" / f"demo_{emotion}_seed{seed}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, bbox_inches="tight"); plt.close(fig)
    print(f"\nfigure saved: {out}")
    if show and hasattr(os, "startfile"):
        os.startfile(out)


def per_emotion(models, data, n, seed, show):
    rng = np.random.default_rng(seed)
    tables = {}
    for sp, name in [("test_ferplus", "FER+ test"), ("test_rafdb", "RAF-DB test")]:
        tab = np.full((7, len(models)), np.nan)
        for k in range(7):
            idx = np.where(data[sp]["y"] == k)[0]
            pick = rng.choice(idx, size=min(n, len(idx)), replace=False)
            for j, m in enumerate(models):
                pred = m.predict(data[sp]["X"][pick]).argmax(1)
                tab[k, j] = 100 * (pred == k).mean()
        tables[name] = tab
        print(f"\n% correct on up to {n} random {name} faces per emotion (small sample: an illustration, not a measurement)")
        print("emotion".ljust(10), *[m.short.rjust(12) for m in models])
        for k in range(7):
            print(CLASSES[k].ljust(10), *[f"{tab[k, j]:12.0f}" for j in range(len(models))])

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, (name, tab) in zip(axes, tables.items()):
        im = ax.imshow(tab, vmin=0, vmax=100, cmap="RdYlGn", aspect="auto")
        ax.set_xticks(range(len(models))); ax.set_xticklabels([m.short for m in models], rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(7)); ax.set_yticklabels(CLASSES); ax.set_title(f"{name}: % correct (n<={n} per emotion)")
        for k in range(7):
            for j in range(len(models)):
                ax.text(j, k, f"{tab[k, j]:.0f}", ha="center", va="center", fontsize=8)
    fig.tight_layout()
    out = ROOT / "results/figures" / f"demo_per_emotion_n{n}_seed{seed}.png"
    fig.savefig(out, dpi=140); plt.close(fig)
    print(f"\nfigure saved: {out}")
    if show and hasattr(os, "startfile"):
        os.startfile(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.replace("%", "%%"), formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emotion", default="random", help="neutral|happy|surprise|sad|angry|disgust|fear|random")
    ap.add_argument("--per-emotion", type=int, default=0, help="N faces per emotion per dataset: print/plot %% correct per model")
    ap.add_argument("--seed", type=int, default=0, help="which random faces to pick")
    ap.add_argument("--show", action="store_true", help="open the saved figure")
    ap.add_argument("--no-latency", action="store_true", help="skip the quick latency measurement")
    a = ap.parse_args()

    data = _load_arrays()
    models = load_all(with_latency=not a.no_latency)
    header(models)
    if a.per_emotion > 0:
        per_emotion(models, data, a.per_emotion, a.seed, a.show)
    else:
        emotion = a.emotion
        if emotion == "random":
            emotion = CLASSES[int(np.random.default_rng(a.seed).integers(0, 7))]
        assert emotion in CLASSES, f"emotion must be one of {CLASSES}"
        one_emotion(models, data, emotion, a.seed, a.show)


if __name__ == "__main__":
    main()
