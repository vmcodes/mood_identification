"""Final CPU latency of every FP32 and INT8 model (ONNX Runtime, batch 1, 1 thread, 50 warm-up + 500 runs, median of 3 repeats).
Run ONLY on an idle machine (plugged in, other apps closed). Writes results/latency_idle.csv; master_results then uses it.
Usage: python src/latency_idle.py
"""
import numpy as np
import pandas as pd

from analysis import variant_dirs
from data import ROOT
from profiling import latency_ms
from quantize import model_channels


def main():
    rows = []
    for c, v, s, mdir, run in variant_dirs():
        ch, _ = model_channels(run)
        path = run / "model.onnx" if v == "fp32" else mdir / "model_int8.onnx"
        reps = [latency_ms(path, (1, ch, 64, 64)) for _ in range(3)]
        rows.append(dict(config=c, variant=v, seed=s, latency_ms=float(np.median([r[0] for r in reps])),
                         latency_p95_ms=float(np.median([r[1] for r in reps])), spread_ms=float(max(r[0] for r in reps) - min(r[0] for r in reps))))
        print(f"{run.name} {v}: {rows[-1]['latency_ms']:.3f} ms (spread {rows[-1]['spread_ms']:.3f})", flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "latency_idle.csv", index=False)


if __name__ == "__main__":
    main()
