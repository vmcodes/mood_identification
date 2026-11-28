"""DEMO 2: the maths of the project, step by step, on ONE real face and the real trained models.

Run it all:            python src/demo_steps.py
Run one part only:     python src/demo_steps.py --part 4        (parts 1-10, see the list below)
Pick another face:     python src/demo_steps.py --emotion fear --index 3     (the index-th RAF-DB test image of that emotion)

Parts
  1  colour -> grayscale                  L = 0.299 R + 0.587 G + 0.114 B
  2  100x100 -> 48x48 by area averaging   each new pixel = average of the block it covers
  3  /255, bilinear resize to 64x64, normalise to -1..1   (manual bilinear checked against PyTorch)
  4  augmentation                         flip, rotation + shift, brightness, contrast (saves a picture row)
  5  one convolution by hand + ReLU       multiply-and-add on a real 3x3 patch
  6  logits -> softmax -> cross-entropy   with a real trained ResNet-18; temperature T = 1 and T = 4
  7  knowledge distillation loss          real teacher + real student: soft term, hard term, total
  8  L1 filter pruning                    which filters of a real layer would be removed at 50%
  9  INT8 quantization                    scale and zero-point; per-tensor vs per-channel on the worst real MobileNetV2 layer
  10 calibration (ECE) and temperature    reproduces ResNet-18's ECE 0.106 -> 0.016 from the saved logits

The file also uses '# %%' cell markers, so VS Code / Spyder can run it cell by cell like a notebook.
No training happens here; every number comes from the real data and the saved models.
"""
import argparse
import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from onnx import numpy_helper
from PIL import Image

from data import CLASSES, IMG_SIZE, ROOT, gpu_augment
from evaluate import compute_metrics, softmax
from quantize import prep

RAF_FOLDER = {"neutral": 7, "happy": 4, "surprise": 1, "sad": 5, "angry": 6, "disgust": 3, "fear": 2}   # RAF-DB folder number of each of our emotions
np.set_printoptions(precision=3, suppress=True, linewidth=140)


def title(n, text):
    print("\n" + "=" * 100 + f"\nPART {n}: {text}\n" + "=" * 100)


def session(path):
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    return s, s.get_inputs()[0].name


def logits_of(run, X48, channels=3):
    s, n = session(ROOT / "runs" / run / "model.onnx")
    x = prep(X48[None], channels)
    return s.run(None, {n: x})[0][0]


# %% ---------------------------------------------------------------- state shared by the parts
S = {}


def load_face(emotion, index):
    folder = ROOT / "data/raw/rafdb/DATASET/test" / str(RAF_FOLDER[emotion])
    files = sorted(folder.glob("*.jpg"))
    path = files[index % len(files)]
    S.update(emotion=emotion, path=path, rgb=np.array(Image.open(path).convert("RGB")))
    print(f"face: RAF-DB test, {emotion}, file {path.name}, colour image of shape {S['rgb'].shape} (rows, columns, R/G/B)")


# %% ---------------------------------------------------------------- 1 grayscale
def part1():
    title(1, "colour -> grayscale")
    rgb = S["rgb"]
    r, c = 50, 50
    R, G, B = (int(v) for v in rgb[r, c])
    L = 0.299 * R + 0.587 * G + 0.114 * B
    pil = int(np.array(Image.fromarray(rgb).convert("L"))[r, c])
    print(f"pixel (row {r}, col {c}): R={R}, G={G}, B={B}")
    print(f"  L = 0.299*{R} + 0.587*{G} + 0.114*{B} = {0.299 * R:.2f} + {0.587 * G:.2f} + {0.114 * B:.2f} = {L:.2f}")
    print(f"  PIL convert('L') gives {pil} (it uses the same weights with integer rounding; difference {abs(L - pil):.2f})")
    print("  weights add up to 1:", 0.299 + 0.587 + 0.114, "so white (255,255,255) stays 255")
    S["gray100"] = Image.fromarray(rgb).convert("L")


# %% ---------------------------------------------------------------- 2 area averaging
def part2():
    title(2, "100x100 -> 48x48 by area averaging (PIL BOX filter)")
    g = np.array(S["gray100"], dtype=np.float64)
    small = np.array(S["gray100"].resize((48, 48), Image.BOX), dtype=np.uint8)
    S["x48"] = small
    scale = 100 / 48
    print(f"each output pixel covers about {scale:.2f} x {scale:.2f} input pixels (100/48)")
    def box_average(i, j):
        """Equal-weight average of the input pixels whose centres lie inside the window of output pixel (i, j)."""
        r0, r1, c0, c1 = i * scale, (i + 1) * scale, j * scale, (j + 1) * scale
        rows = [r for r in range(100) if r0 < r + 0.5 <= r1]
        cols = [c for c in range(100) if c0 < c + 0.5 <= c1]
        return g[np.ix_(rows, cols)].mean(), rows, cols
    val, rows, cols = box_average(10, 10)
    print(f"output pixel (10,10): window covers input rows {rows[0]}-{rows[-1]} and columns {cols[0]}-{cols[-1]} ({len(rows)}x{len(cols)} pixels)")
    print(f"  average of those pixels (equal weights) = {val:.2f};  PIL BOX result = {small[10, 10]}")
    diff = max(abs(box_average(i, j)[0] - small[i, j]) for i in range(48) for j in range(48))
    print(f"  checked for all 48x48 output pixels: largest difference from PIL = {diff:.2f} grey levels (just rounding to whole numbers)")
    print("toy example: block [10 20; 30 40] -> (10+20+30+40)/4 =", np.mean([10, 20, 30, 40]))
    print("shape now:", small.shape, " dtype:", small.dtype, " (same format as FER+)")


# %% ---------------------------------------------------------------- 3 scale, resize, normalise
def part3():
    title(3, "scale to 0-1, resize 48->64 (bilinear), normalise to -1..1")
    x = torch.from_numpy(S["x48"]).float().div(255)[None, None]
    print("step 1  /255: pixel (10,10):", int(S["x48"][10, 10]), "->", round(float(x[0, 0, 10, 10]), 4))
    xr = F.interpolate(x, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False, antialias=True)
    # manual bilinear for output pixel (20, 25): source position = (dst + 0.5) * 48/64 - 0.5
    sc = 48 / IMG_SIZE
    def manual(i, j):
        yy, xx = (i + 0.5) * sc - 0.5, (j + 0.5) * sc - 0.5
        y0, x0 = int(math.floor(yy)), int(math.floor(xx)); fy, fx = yy - y0, xx - x0
        g = lambda a, b: float(x[0, 0, min(max(a, 0), 47), min(max(b, 0), 47)])
        top = g(y0, x0) * (1 - fx) + g(y0, x0 + 1) * fx
        bot = g(y0 + 1, x0) * (1 - fx) + g(y0 + 1, x0 + 1) * fx
        return top * (1 - fy) + bot * fy, (yy, xx), (g(y0, x0), g(y0, x0 + 1), g(y0 + 1, x0), g(y0 + 1, x0 + 1))
    val, (yy, xx), nb = manual(20, 25)
    print(f"step 2  bilinear: output pixel (20,25) comes from source position ({yy:.3f}, {xx:.3f})")
    print(f"        the four neighbours are {np.round(nb, 4)}; blend horizontally, then vertically -> {val:.5f}")
    print(f"        PyTorch gives {float(xr[0, 0, 20, 25]):.5f}  (difference {abs(val - float(xr[0, 0, 20, 25])):.1e})")
    xr2 = F.interpolate(x, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False, antialias=False)
    print(f"        antialias=True vs False when enlarging: max difference {float((xr - xr2).abs().max()):.1e} (so it has no effect here)")
    xn = (xr - 0.5) / 0.5
    print(f"step 3  normalise (x-0.5)/0.5: range before [{float(xr.min()):.3f}, {float(xr.max()):.3f}] -> after [{float(xn.min()):.3f}, {float(xn.max()):.3f}]")
    print("        examples: 0 -> -1, 0.5 -> 0, 1 -> +1, 0.8 ->", (0.8 - 0.5) / 0.5)
    three = xn.expand(-1, 3, -1, -1)
    print("step 4  channels: gray copied 3 times for ResNet-18/MobileNetV2 ->", tuple(three.shape), "; Mini-Xception keeps", tuple(xn.shape))
    same = np.allclose(prep(S["x48"][None], 3), three.numpy(), atol=1e-6)
    print("        identical to the experiments' own pipeline (quantize.prep):", same)
    S["x01"], S["x64"], S["xn"] = x, xr, xn


# %% ---------------------------------------------------------------- 4 augmentation
def part4():
    title(4, "augmentation (training only): flip, rotation + shift, brightness, contrast")
    x = S["x01"]
    print("flip: a row [1 2 3 4] becomes", np.array([1, 2, 3, 4])[::-1])
    a = math.radians(10)
    print(f"rotation of 10 degrees: cos={math.cos(a):.3f}, sin={math.sin(a):.3f}; the point (10, 0) moves to ({10 * math.cos(a):.2f}, {10 * math.sin(a):.2f})")
    print("brightness x1.2: pixel 100 ->", 100 * 1.2, "; contrast factor 1.2 around mean 100: pixel 150 ->", (150 - 100) * 1.2 + 100, ", pixel 60 ->", (60 - 100) * 1.2 + 100)
    gen = torch.Generator().manual_seed(0)
    aug = [gpu_augment(x.clone(), gen) for _ in range(5)]            # the project's own augmentation code, on the CPU here
    fig, ax = plt.subplots(1, 6, figsize=(13, 2.6))
    ax[0].imshow(x[0, 0], cmap="gray", vmin=0, vmax=1); ax[0].set_title("original 48x48")
    for k, im in enumerate(aug):
        ax[k + 1].imshow(im[0, 0], cmap="gray", vmin=0, vmax=1); ax[k + 1].set_title(f"augmented {k + 1}")
    for a_ in ax: a_.axis("off")
    out = ROOT / "results/figures/demo_steps_augmentation.png"
    fig.savefig(out, dpi=130, bbox_inches="tight"); plt.close(fig)
    print("picture saved:", out)
    open_file(out)


# %% ---------------------------------------------------------------- 5 convolution
def part5():
    title(5, "one convolution by hand, then ReLU")
    xn = S["xn"][0, 0].numpy()
    r, c = 40, 30
    patch = xn[r:r + 3, c:c + 3]
    filt = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=np.float32)        # detects vertical edges
    print("3x3 patch of the normalised image (rows 40-42, cols 30-32):\n", patch)
    print("vertical-edge filter:\n", filt)
    terms = patch * filt
    print("multiply matching entries:\n", terms)
    manual = float(terms.sum())
    torch_val = float(F.conv2d(torch.from_numpy(patch)[None, None], torch.from_numpy(filt)[None, None])[0, 0, 0, 0])
    print(f"add them all up = {manual:.4f}   (PyTorch conv2d gives {torch_val:.4f})")
    print(f"ReLU = max(0, x): {manual:.4f} -> {max(0.0, manual):.4f};  ReLU on [-2, 3, 0.5, -1] ->", np.maximum(0, [-2, 3, 0.5, -1]))
    print("parameters of a 3x3 conv with 3 input channels and 8 filters: 8*3*9 =", 8 * 3 * 9, "; FLOPs on 64x64 =", 8 * 3 * 9 * 64 * 64)


# %% ---------------------------------------------------------------- 6 softmax
def part6():
    title(6, "real logits -> softmax -> cross-entropy (ResNet-18 baseline)")
    lg = logits_of("resnet18_base_s0", S["x48"])
    true = CLASSES.index(S["emotion"])
    print("classes:", CLASSES, "\nlogits :", lg)
    e = np.exp(lg - lg.max())
    p = e / e.sum()
    print("softmax: exp(each logit) / sum  ->", p, " sum =", round(float(p.sum()), 6))
    print(f"prediction = {CLASSES[int(p.argmax())]} with confidence {100 * p.max():.1f}%; true emotion = {S['emotion']}")
    print(f"cross-entropy loss = -ln(p_true) = -ln({p[true]:.4f}) = {-math.log(max(p[true], 1e-12)):.3f}")
    for T in (1, 4):
        z = lg / T; ez = np.exp(z - z.max()); print(f"temperature T={T}: probabilities {ez / ez.sum()}")
    print("worked example from the report: logits [3,1,0] -> T=1:", np.round(softmax(np.array([[3., 1., 0.]]))[0], 3), " T=4:", np.round(softmax(np.array([[3., 1., 0.]]) / 4)[0], 3))
    S["logits_teacher"] = lg


# %% ---------------------------------------------------------------- 7 distillation
def part7():
    title(7, "knowledge distillation loss: real teacher, real student")
    T, alpha = 4.0, 0.7                                             # the values chosen for MobileNetV2
    zt = torch.from_numpy(logits_of("resnet18_base_s2", S["x48"]))   # the actual teacher used in the project
    zs = torch.from_numpy(logits_of("mbv2_base_s0", S["x48"]))       # an untouched baseline MobileNetV2, as a stand-in student
    y = torch.tensor(CLASSES.index(S["emotion"]))
    pt, ps = F.softmax(zt / T, -1), F.log_softmax(zs / T, -1)
    kl = float((pt * (pt.log() - ps)).sum())
    ce = float(F.cross_entropy(zs[None], y[None]))
    print(f"teacher (ResNet-18, seed 2) logits {zt.numpy()}")
    print(f"student (MobileNetV2)       logits {zs.numpy()}")
    print(f"teacher soft answer at T={T:g}: {pt.numpy()}")
    print(f"student soft answer at T={T:g}: {ps.exp().numpy()}")
    print(f"KL(teacher || student)            = {kl:.4f}")
    print(f"soft term  alpha*T^2*KL           = {alpha} * {T * T:g} * {kl:.4f} = {alpha * T * T * kl:.4f}")
    print(f"hard term  (1-alpha)*CE(true)     = {1 - alpha:.1f} * {ce:.4f} = {(1 - alpha) * ce:.4f}")
    print(f"total KD loss                     = {alpha * T * T * kl + (1 - alpha) * ce:.4f}")
    print("toy KL check: p=[0.7,0.2,0.1], q=[0.5,0.3,0.2] ->", round(float(sum(a * math.log(a / b) for a, b in zip([0.7, 0.2, 0.1], [0.5, 0.3, 0.2]))), 4), "(= 0.085 in the guide)")


# %% ---------------------------------------------------------------- 8 pruning
def part8():
    title(8, "L1 filter pruning on a real layer (layer1.0.conv1 of the trained ResNet-18)")
    sd = torch.load(ROOT / "runs/resnet18_base_s0/best.pt", map_location="cpu")
    W = sd["layer1.0.conv1.weight"].numpy()                   # (out_channels, in_channels, 3, 3)
    scores = np.abs(W).reshape(W.shape[0], -1).sum(1)          # L1 norm of every filter
    order = np.argsort(scores)
    k = W.shape[0] // 2
    print(f"layer has {W.shape[0]} filters, each of shape {W.shape[1:]}")
    print("toy example: filter [0.5, -0.3, 0.2, -0.1] -> |0.5|+|-0.3|+|0.2|+|-0.1| =", 0.5 + 0.3 + 0.2 + 0.1)
    print("L1 score of the 5 weakest filters :", np.round(scores[order[:5]], 2), " (filter numbers", order[:5], ")")
    print("L1 score of the 5 strongest filters:", np.round(scores[order[-5:]], 2))
    print(f"pruning 50% removes the {k} lowest-scoring filters; the {W.shape[0] - k} strongest are kept")
    print(f"weights in this layer: {W.size:,} -> {W.size // 2:,}; the next layer (conv2) also loses {k} input channels")
    print("(src/prune.py applies this to the first conv of every ResNet block, and the 'skip' rule leaves layer2.0 and layer3.0 untouched)")


# %% ---------------------------------------------------------------- 9 quantization
def fake_quant(w, scale):
    return np.clip(np.round(w / scale), -127, 127) * scale


def part9():
    title(9, "INT8 quantization: scale and zero-point, then per-tensor vs per-channel")
    lo, hi = -1.0, 2.0
    S_, Z = (hi - lo) / 255, round(-lo / ((hi - lo) / 255))
    q = round(0.4 / S_) + Z
    print(f"range [{lo}, {hi}] over 255 steps: scale S = {S_:.5f} (= 1/85), zero-point Z = {Z}")
    print(f"real 0.4 -> q = round(0.4/S) + Z = {round(0.4 / S_)} + {Z} = {q}; back: S*(q-Z) = {S_ * (q - Z):.4f}; real 0 -> q = {round(0 / S_) + Z} (= Z, so zero is exact)")
    print("\nTwo-channel toy example from the guide (symmetric 8-bit, 127 steps): channel A max 10, channel B max 0.1")
    s_t, s_c = 10 / 127, 0.1 / 127
    for w in (0.05, 0.03):
        print(f"  weight {w}: per-tensor -> {fake_quant(np.array([w]), s_t)[0]:.4f}   per-channel -> {fake_quant(np.array([w]), s_c)[0]:.4f}")

    print("\nNow the real thing: the depthwise layer of the trained MobileNetV2 whose channels differ the most (weights after batch-norm folding, from model.onnx)")
    m = onnx.load(str(ROOT / "runs/mbv2_base_s0/model.onnx"))
    best = None
    for init in m.graph.initializer:
        w = numpy_helper.to_array(init)
        if w.ndim == 4 and w.shape[1] == 1 and w.shape[2] == 3:                  # depthwise 3x3: (channels, 1, 3, 3)
            mx = np.abs(w).reshape(w.shape[0], -1).max(1)
            mx = mx[mx > 0]
            if len(mx) and (best is None or mx.max() / mx.min() > best[1]):
                best = (init.name, mx.max() / mx.min(), w)
    name, ratio, w = best
    chmax = np.abs(w).reshape(w.shape[0], -1).max(1)
    print(f"layer {name}: {w.shape[0]} channels; largest channel max |w| = {chmax.max():.3f}, smallest non-zero = {chmax[chmax > 0].min():.5f}; ratio = {ratio:,.0f}x")
    s_tensor = np.abs(w).max() / 127
    wq_t = fake_quant(w, s_tensor)
    wq_c = np.stack([fake_quant(w[i], max(np.abs(w[i]).max(), 1e-12) / 127) for i in range(w.shape[0])])
    zero_t = [(np.abs(w[i]).max() > 0) and not np.any(wq_t[i]) for i in range(w.shape[0])]
    zero_c = [(np.abs(w[i]).max() > 0) and not np.any(wq_c[i]) for i in range(w.shape[0])]
    rel = lambda wq: np.mean([np.abs(wq[i] - w[i]).max() / max(np.abs(w[i]).max(), 1e-12) for i in range(w.shape[0])])
    print(f"per-tensor : one scale {s_tensor:.5f} for the whole layer -> {sum(zero_t)} of {w.shape[0]} channels become ALL ZERO; average worst-case error per channel {100 * rel(wq_t):.1f}% of its own range")
    print(f"per-channel: one scale per channel                       -> {sum(zero_c)} of {w.shape[0]} channels become all zero; average worst-case error per channel {100 * rel(wq_c):.1f}% of its own range")
    print("=> this is why plain per-tensor INT8 hurts MobileNetV2 (and per-channel does not).")


# %% ---------------------------------------------------------------- 10 calibration
def part10():
    title(10, "calibration: ECE and temperature scaling from the saved logits (ResNet-18 baseline, seed 0)")
    run = ROOT / "runs/resnet18_base_s0"
    for sp, name in [("test_ferplus", "FER+ test"), ("test_rafdb", "RAF-DB test")]:
        lg, y = np.load(run / f"logits_{sp}.npy"), np.load(run / f"labels_{sp}.npy")
        m1 = compute_metrics(lg, y)
        m2 = compute_metrics(lg / 2.15, y)                     # T = 2.15, the temperature fitted on FER+ validation
        print(f"{name}: accuracy {100 * m1['accuracy']:.1f}%   ECE with T=1: {m1['ece']:.3f}   ECE with T=2.15: {m2['ece']:.3f}   accuracy with T=2.15: {100 * m2['accuracy']:.1f}% (unchanged)")
    print("report values (3-seed mean): FER+ ECE 0.106 -> 0.016, RAF-DB ECE 0.250 -> 0.151")
    print("example: logits [4,1,0]: T=1 top prob", round(float(softmax(np.array([[4., 1., 0.]]))[0, 0]), 3), "; T=2 top prob", round(float(softmax(np.array([[4., 1., 0.]]) / 2)[0, 0]), 3), "(same winner, less confident)")


PARTS = {1: part1, 2: part2, 3: part3, 4: part4, 5: part5, 6: part6, 7: part7, 8: part8, 9: part9, 10: part10}
NEEDS = {2: [1], 3: [1, 2], 4: [1, 2, 3], 5: [1, 2, 3], 6: [1, 2], 7: [1, 2], 8: [], 9: [], 10: []}


def open_file(p):
    if os.environ.get("DEMO_SHOW") and hasattr(os, "startfile"):
        os.startfile(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__.replace("%", "%%"), formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", type=int, default=0, help="run only this part (1-10); 0 = all")
    ap.add_argument("--emotion", default="happy", choices=CLASSES, help="emotion of the RAF-DB test face to use")
    ap.add_argument("--index", type=int, default=0, help="which RAF-DB test face of that emotion (0 = first)")
    ap.add_argument("--show", action="store_true", help="open the saved picture")
    a = ap.parse_args()
    if a.show:
        os.environ["DEMO_SHOW"] = "1"
    load_face(a.emotion, a.index)
    todo = list(PARTS) if a.part == 0 else NEEDS.get(a.part, []) + [a.part]
    quiet = set(todo) - {a.part} if a.part else set()
    import contextlib, io
    for n in todo:
        if n in quiet:
            with contextlib.redirect_stdout(io.StringIO()):         # prerequisites run silently when one part is asked for
                PARTS[n]()
        else:
            PARTS[n]()


if __name__ == "__main__":
    main()
