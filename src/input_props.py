"""Extra 6c: which property of RAF-DB images makes INT8 hurt more? Interventions on the RAF-DB TEST inputs, scored with existing models.

(1) dataset statistics of the 48x48 grey test images: mean intensity, per-image contrast (std), sharpness (mean absolute gradient), saturation;
(2) intervention variants (RAF-DB variants are rebuilt from the original 100x100 colour crops where the downscale changes):
    RAF-DB test: box (current pipeline), lanczos, bilinear (other downscale filters); sharpen (unsharp mask until the mean gradient reaches FER+'s);
                 contrast (per-image contrast scaled about each image's own mean to FER+'s average); both
    FER+ test:   native; soft (Gaussian blur until the mean gradient falls to RAF-DB's); lowcontrast (scaled to RAF-DB's average); both
    RAF-DB images are softer and lower in contrast than FER+, so the two-way test is: do RAF-DB images that look like FER+ lose less under INT8,
    and do FER+ images that look like RAF-DB lose more?
(3) for the forward MobileNetV2 models (3 seeds): FP32 and INT8 (per-tensor, per-channel) accuracy on every variant, and the INT8 loss.
If an intervention removes (or creates) the extra INT8 loss, that image property is responsible; if not, it is not sufficient.
Usage: python src/input_props.py [--stats]  ->  results/input_stats.csv, results/input_props.csv, results/input_props_runs.csv
"""
import sys

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter

from data import ROOT, _load_arrays
from quantize import prep
from prep_rafdb import RAF, RAF_TO_PROJECT

R = ROOT / "results"


def stats(X):
    X = X.astype(np.float32)
    gx, gy = np.abs(np.diff(X, axis=2)).mean((1, 2)), np.abs(np.diff(X, axis=1)).mean((1, 2))
    return dict(mean=X.mean(), mean_img_std=X.std((1, 2)).mean(), mean_of_img_means_std=X.mean((1, 2)).std(), sharpness=((gx + gy) / 2).mean(),
                frac_dark_lt30=(X < 30).mean(), frac_bright_gt225=(X > 225).mean(), p1=np.percentile(X, 1), p99=np.percentile(X, 99))


def raf_test_originals():
    """The RAF-DB test images in the same order as rafdb_48.npz's test split (prep_rafdb's loop order)."""
    paths = []
    for folder in sorted((RAF / "DATASET" / "test").iterdir()):
        paths += sorted(folder.glob("*.jpg"))
    return paths


def downscale(paths, how):
    flt = {"box": Image.BOX, "lanczos": Image.LANCZOS, "bilinear": Image.BILINEAR}[how]
    return np.stack([np.array(Image.open(p).convert("L").resize((48, 48), flt), dtype=np.uint8) for p in paths])


def scale_contrast(X, k):
    """Scale each image's contrast by k about its own mean (keeps every image's mean intensity)."""
    X = X.astype(np.float32); m = X.mean((1, 2), keepdims=True)
    return np.clip((X - m) * k + m, 0, 255).round().astype(np.uint8)


def blur(X, sigma):
    return np.clip(np.stack([gaussian_filter(x.astype(np.float32), sigma) for x in X]), 0, 255).round().astype(np.uint8)


def sharpen(X, amount, sigma=1.0):
    X = X.astype(np.float32)
    return np.clip(np.stack([x + amount * (x - gaussian_filter(x, sigma)) for x in X]), 0, 255).round().astype(np.uint8)


def session(path, threads=4):
    so = ort.SessionOptions(); so.intra_op_num_threads = threads
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"]); return s, s.get_inputs()[0].name


def predict(path, X):
    s, n = session(path); x = prep(X, 3)
    return np.concatenate([s.run(None, {n: x[i:i + 1]})[0] for i in range(len(x))])


def main(stats_only=False):
    A = _load_arrays()
    Xf = A["test_ferplus"]["X"]
    raf_npz = np.load(ROOT / "data/processed/rafdb_48.npz"); Xr = raf_npz["X"][raf_npz["split"] == "test"]; yr = raf_npz["y"][raf_npz["split"] == "test"]
    paths = raf_test_originals()
    box = downscale(paths, "box")
    assert len(paths) == len(Xr) and np.array_equal(box, Xr), "rebuilt box-downscaled test images must equal rafdb_48.npz"
    sf, sr = stats(Xf), stats(box)
    # RAF-DB -> FER+-like: unsharp-mask amount that reaches FER+'s sharpness, contrast scale that reaches FER+'s per-image contrast
    amt = next((a for a in np.arange(0.0, 6.01, 0.25) if stats(sharpen(box[:600], a))["sharpness"] >= sf["sharpness"]), 6.0)
    kc = sf["mean_img_std"] / sr["mean_img_std"]
    variants = {"box": box, "lanczos": downscale(paths, "lanczos"), "bilinear": downscale(paths, "bilinear"), "sharpen": sharpen(box, amt),
                "contrast": scale_contrast(box, kc), "both": scale_contrast(sharpen(box, amt), kc)}
    # FER+ -> RAF-DB-like: blur sigma that lowers sharpness to RAF-DB's, contrast scaled down to RAF-DB's
    sig = next((s for s in np.arange(0.1, 3.01, 0.1) if stats(blur(Xf[:600], s))["sharpness"] <= sr["sharpness"]), 3.0)
    kd = sr["mean_img_std"] / sf["mean_img_std"]
    fvar = {"FER+ native": Xf, "FER+ soft": blur(Xf, sig), "FER+ lowcontrast": scale_contrast(Xf, kd), "FER+ both": scale_contrast(blur(Xf, sig), kd)}
    print(f"unsharp amount {amt:.2f}, contrast scale up {kc:.3f}; FER+ blur sigma {sig:.1f}, contrast scale down {kd:.3f}")
    rows = [dict(set=k, **stats(v)) for k, v in fvar.items()] + [dict(set=f"RAF-DB {k}", **stats(v)) for k, v in variants.items()]
    st = pd.DataFrame(rows); st.to_csv(R / "input_stats.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print(st.round(2).to_string(index=False))
    if stats_only:
        return

    out = []
    for s in (0, 1, 2):
        run = ROOT / "runs" / f"mbv2_base_s{s}"
        models = {"fp32": run / "model.onnx", "int8_pt": run / f"int8_pt_minmax_n300_c{s}" / "model_int8.onnx", "int8_pc": run / f"int8_pc_minmax_n300_c{s}" / "model_int8.onnx"}
        for vname, X in list({f"RAF-DB {k}": v for k, v in variants.items()}.items()) + list(fvar.items()):
            y = A["test_ferplus"]["y"] if vname.startswith("FER+") else yr
            lg = {k: predict(p, X) for k, p in models.items()}
            for k in ("int8_pt", "int8_pc"):
                out.append(dict(seed=s, variant=vname, quant=k, acc_fp32=(lg["fp32"].argmax(1) == y).mean(), acc_int8=(lg[k].argmax(1) == y).mean(),
                                flip=(lg["fp32"].argmax(1) != lg[k].argmax(1)).mean()))
        print("seed", s, "done", flush=True)
    df = pd.DataFrame(out); df["loss"] = df.acc_fp32 - df.acc_int8
    df.to_csv(R / "input_props_runs.csv", index=False)
    t = df.groupby(["variant", "quant"], sort=False)[["acc_fp32", "acc_int8", "loss", "flip"]].agg(["mean", "std"])
    t.columns = ["_".join(c) for c in t.columns]; t.reset_index().to_csv(R / "input_props.csv", index=False)
    print((t * 1).round(4).to_string())


if __name__ == "__main__":
    main("--stats" in sys.argv)
