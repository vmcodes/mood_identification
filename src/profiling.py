"""Step 1.16: model cost measurements: parameters, FLOPs, file size, ONNX export check, CPU latency.

(Named profiling.py, not profile.py: a file called profile.py shadows Python's standard-library `profile` module.)
FLOPs convention: fvcore counts one multiply-add as one FLOP (same as Paper 3).
Latency protocol: ONNX Runtime CPU, batch 1, 1 thread, 50 warm-up + 500 timed runs, median and 95th percentile.
"""
import json
import logging
import time
import warnings
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch


def count_params(model):
    return int(sum(p.numel() for p in model.parameters()))


def count_flops(model, shape=(1, 3, 64, 64)):
    from fvcore.nn import FlopCountAnalysis
    logging.getLogger("fvcore").setLevel(logging.ERROR)      # silence "unsupported operator" notes (ReLU, pooling...)
    model = model.eval().cpu()
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return int(FlopCountAnalysis(model, torch.randn(*shape)).total())


def file_size_mb(path):
    return Path(path).stat().st_size / 1e6


def export_onnx(model, path, shape=(1, 3, 64, 64), opset=17):
    """Export in eval mode with a fixed input shape (batch 1), legacy TorchScript exporter."""
    model = model.eval().cpu()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(model, torch.randn(*shape), str(path), input_names=["input"], output_names=["logits"],
                          opset_version=opset, dynamo=False)
    return str(path)


def verify_onnx(model, onnx_path, shape=(1, 3, 64, 64), n=20, seed=0):
    """Max abs difference between PyTorch and ONNX Runtime outputs on n random inputs (expect < ~1e-4)."""
    model = model.eval().cpu()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    g = torch.Generator().manual_seed(seed)
    worst = 0.0
    for _ in range(n):
        x = torch.randn(*shape, generator=g)
        with torch.no_grad():
            ref = model(x).numpy()
        out = sess.run(None, {"input": x.numpy()})[0]
        worst = max(worst, float(np.abs(ref - out).max()))
    return worst


def latency_ms(onnx_path, shape=(1, 3, 64, 64), warmup=50, runs=500, threads=1):
    """(median, p95) latency in ms of one forward pass; model only, no data loading."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    x = np.random.randn(*shape).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {name: x})
    t = []
    for _ in range(runs):
        s = time.perf_counter()
        sess.run(None, {name: x})
        t.append((time.perf_counter() - s) * 1000)
    return float(np.median(t)), float(np.percentile(t, 95))


def profile_model(model, out_dir, shape=(1, 3, 64, 64), name="model", latency_repeats=1):
    """Everything above for one FP32 model. Writes <out_dir>/<name>.onnx and <out_dir>/profile.json."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = export_onnx(model, out_dir / f"{name}.onnx", shape)
    meds = [latency_ms(onnx_path, shape) for _ in range(latency_repeats)]
    res = {
        "params": count_params(model),
        "flops": count_flops(model, shape),
        "onnx_size_mb": file_size_mb(onnx_path),
        "onnx_max_abs_diff": verify_onnx(model, onnx_path, shape),
        "latency_ms_median": float(np.median([m[0] for m in meds])),     # median of medians if repeated
        "latency_ms_p95": float(np.median([m[1] for m in meds])),
        "input_shape": list(shape),
        "threads": 1,
    }
    (out_dir / "profile.json").write_text(json.dumps(res, indent=2))
    return res


# ------------------------------------------------------------------ self-checks (Step 1.16)
if __name__ == "__main__":
    import tempfile

    import torch.nn as nn
    import torchvision

    m = torchvision.models.resnet18(weights=None)
    m.fc = nn.Linear(512, 7)
    shape = (1, 3, 64, 64)
    print(f"ResNet-18 (7-class head) params: {count_params(m):,}  (expect ~11.18M)")

    # hand-computable FLOPs: one conv 3->8, 3x3, 'same', on 64x64 = 8*3*9*64*64
    conv = nn.Conv2d(3, 8, 3, padding=1, bias=False)
    print(f"single conv FLOPs: fvcore {count_flops(conv, shape):,} vs hand {8 * 3 * 9 * 64 * 64:,}")
    print(f"ResNet-18 FLOPs at 64x64: {count_flops(m, shape):,}  | first 7x7 conv alone: {64 * 3 * 49 * 32 * 32:,}")

    with tempfile.TemporaryDirectory() as d:
        r = profile_model(m, d, shape, "resnet18_untrained")
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
        reps = [latency_ms(Path(d) / "resnet18_untrained.onnx")[0] for _ in range(3)]
        print("median latency over 3 repeats (ms):", [round(x, 3) for x in reps],
              f"spread {100 * (max(reps) - min(reps)) / np.median(reps):.1f}%")
