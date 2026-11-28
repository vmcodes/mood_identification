"""Step 1.15: evaluation metrics computed from saved logits (numpy, no GPU needed).

Metrics: accuracy, macro-F1, per-class recall, confusion matrix, ECE (15 bins).
`compute_metrics(logits, labels, mask)` takes an optional boolean mask so the same logits can be scored on the
full set and on the de-duplicated subset (`~dup_in_train`).
"""
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score

N_CLASSES = 7
CLASSES = ["neutral", "happy", "surprise", "sad", "angry", "disgust", "fear"]


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def ece(probs, labels, n_bins=15):
    """Expected calibration error: sum over confidence bins of (n_bin / N) * |accuracy(bin) - confidence(bin)|."""
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def compute_metrics(logits, labels, mask=None, n_bins=15):
    """All metrics for one set of logits (N,7) and labels (N,). mask selects a subset (e.g. de-duplicated)."""
    if mask is not None:
        logits, labels = logits[mask], labels[mask]
    probs = softmax(logits)
    pred = probs.argmax(axis=1)
    cm = confusion_matrix(labels, pred, labels=range(N_CLASSES))
    support = cm.sum(axis=1)
    recall = np.where(support > 0, np.diag(cm) / np.maximum(support, 1), np.nan)   # nan if class absent
    return {
        "n": int(len(labels)),
        "accuracy": float((pred == labels).mean()),
        "macro_f1": float(f1_score(labels, pred, labels=range(N_CLASSES), average="macro", zero_division=0)),
        "per_class_recall": [None if np.isnan(r) else float(r) for r in recall],
        "support": support.tolist(),
        "confusion": cm.tolist(),                      # rows = true class, columns = predicted class
        "ece": ece(probs, labels, n_bins),
    }


# ------------------------------------------------------------------ run a model, save everything (Step 1.17)
EVAL_SPLITS = ["val", "test_ferplus", "test_rafdb"]


def predict_logits(model, loader, device="cuda"):
    """Raw logits (N,7) as float32 numpy, in loader order. Model in eval mode, no gradients, fp32."""
    import torch
    model = model.eval().to(device)
    out = []
    with torch.no_grad():
        for x, _, _ in loader:
            out.append(model(x.to(device)).float().cpu())
    return torch.cat(out).numpy()


def metrics_from_arrays(logits, labels, dup_in_train=None):
    """{'full': metrics} plus {'dedup': metrics} when a dup_in_train mask exists (FER+ val/test)."""
    res = {"full": compute_metrics(logits, labels)}
    if dup_in_train is not None:
        res["dedup"] = compute_metrics(logits, labels, mask=~dup_in_train)
    return res


def evaluate_run(model, loaders, run_dir, device="cuda", splits=EVAL_SPLITS):
    """Run `model` on each split, save logits/labels/dup masks into run_dir, write metrics.json, return the metrics dict.

    Saved per split: logits_<split>.npy, labels_<split>.npy, and dup_<split>.npy for the FER+ splits.
    Any metric can later be recomputed from these files with `reload_metrics(run_dir)`.
    """
    import json
    from pathlib import Path
    run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    allm = {}
    for sp in splits:
        ld = loaders[sp]
        logits = predict_logits(model, ld, device)
        labels = ld.y.cpu().numpy()
        dup = ld.dup_in_train
        np.save(run_dir / f"logits_{sp}.npy", logits)
        np.save(run_dir / f"labels_{sp}.npy", labels)
        if dup is not None:
            np.save(run_dir / f"dup_{sp}.npy", dup)
        allm[sp] = metrics_from_arrays(logits, labels, dup)
    (run_dir / "metrics.json").write_text(json.dumps(allm, indent=2))
    return allm


def reload_metrics(run_dir, splits=EVAL_SPLITS):
    """Recompute every metric from the files saved by evaluate_run (no model needed)."""
    from pathlib import Path
    run_dir = Path(run_dir)
    out = {}
    for sp in splits:
        if not (run_dir / f"logits_{sp}.npy").exists():
            continue
        dup_path = run_dir / f"dup_{sp}.npy"
        out[sp] = metrics_from_arrays(np.load(run_dir / f"logits_{sp}.npy"), np.load(run_dir / f"labels_{sp}.npy"),
                                      np.load(dup_path) if dup_path.exists() else None)
    return out


# ------------------------------------------------------------------ self-checks (Steps 1.15, 1.17)
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    N = 20000

    # 1. perfect, fully confident predictions -> ECE ~ 0, accuracy 1
    y = rng.integers(0, 7, N)
    logits = np.full((N, 7), -20.0); logits[np.arange(N), y] = 20.0
    m = compute_metrics(logits, y)
    print(f"perfect + confident : acc {m['accuracy']:.3f}  macroF1 {m['macro_f1']:.3f}  ECE {m['ece']:.4f}  (expect ECE ~ 0)")
    assert m["ece"] < 1e-3 and m["accuracy"] == 1.0

    # 2. random predictions with 0.99 confidence -> ECE ~ 0.99 - 1/7 = 0.847
    pred = rng.integers(0, 7, N)
    logits = np.zeros((N, 7)); logits[np.arange(N), pred] = np.log(0.99 / (0.01 / 6))
    m = compute_metrics(logits, y)
    print(f"random + 0.99 conf  : acc {m['accuracy']:.3f}  ECE {m['ece']:.3f}  (expect ~0.847)")
    assert abs(m["ece"] - (0.99 - 1 / 7)) < 0.02

    # 3. calibrated by construction: confidence 0.7, right 70% of the time -> ECE ~ 0
    right = rng.random(N) < 0.7
    pred = np.where(right, y, (y + rng.integers(1, 7, N)) % 7)
    logits = np.zeros((N, 7)); logits[np.arange(N), pred] = np.log(0.7 / (0.3 / 6))
    m = compute_metrics(logits, y)
    print(f"calibrated 0.7      : acc {m['accuracy']:.3f}  ECE {m['ece']:.4f}  (expect ~0)")
    assert m["ece"] < 0.02

    # 4. hand-checkable example for recall / confusion / mask
    y4 = np.array([0, 0, 1, 1, 1, 2])
    p4 = np.array([0, 1, 1, 1, 2, 2])
    lg = np.full((6, 7), -5.0); lg[np.arange(6), p4] = 5.0
    m = compute_metrics(lg, y4)
    print("hand example recall (classes 0-2):", [round(r, 3) for r in m["per_class_recall"][:3]],
          "| class 3 absent ->", m["per_class_recall"][3])
    assert m["per_class_recall"][:3] == [0.5, 2 / 3, 1.0] and m["per_class_recall"][3] is None
    assert m["confusion"][0][:3] == [1, 1, 0] and m["confusion"][1][:3] == [0, 2, 1]
    sub = compute_metrics(lg, y4, mask=np.array([1, 1, 1, 1, 0, 0], bool))
    print("masked subset n =", sub["n"], " acc =", sub["accuracy"])
    assert sub["n"] == 4 and sub["accuracy"] == 0.75

    # 5. agrees with plain sklearn accuracy / macro-F1 on noisy data
    from sklearn.metrics import accuracy_score
    lg = rng.normal(size=(N, 7)); lg[np.arange(N), y] += 1.5
    m = compute_metrics(lg, y)
    print(f"noisy logits        : acc {m['accuracy']:.4f} (sklearn {accuracy_score(y, lg.argmax(1)):.4f}), macroF1 {m['macro_f1']:.4f}, ECE {m['ece']:.4f}")
    assert abs(m["accuracy"] - accuracy_score(y, lg.argmax(1))) < 1e-12
    print("all metric checks passed")

    # ---- Step 1.17: run an untrained ResNet-18 on the real loaders, save, reload
    import json
    import tempfile
    import warnings

    import torch.nn as nn
    import torchvision
    from data import make_loaders

    warnings.filterwarnings("ignore")
    torch.manual_seed(0)
    net = torchvision.models.resnet18(weights=None); net.fc = nn.Linear(512, 7)
    L = make_loaders(128, seed=0, channels=3)
    run = Path(tempfile.mkdtemp())
    res = evaluate_run(net, L, run)
    print("saved files:", sorted(p.name for p in run.iterdir()))
    for sp, r in res.items():
        line = f"{sp:13s} full n={r['full']['n']} acc={r['full']['accuracy']:.3f} ece={r['full']['ece']:.3f}"
        if "dedup" in r:
            line += f" | dedup n={r['dedup']['n']} acc={r['dedup']['accuracy']:.3f}"
        print(line)
    print("untrained model near chance (all within 5%..60%):", all(0.05 < r["full"]["accuracy"] < 0.60 for r in res.values()))

    again = reload_metrics(run)
    saved = json.loads((run / "metrics.json").read_text())
    print("reloaded-from-logits metrics identical to metrics.json:", json.loads(json.dumps(again)) == saved)
    n_ok = all(np.load(run / f"logits_{sp}.npy").shape == (L[sp].n, 7) for sp in EVAL_SPLITS)
    print("logit file shapes match split sizes:", n_ok)
    ld_a = np.load(run / "logits_val.npy"); ld_b = predict_logits(net, L["val"])
    print("predicting twice gives identical logits (no randomness in eval):", bool(np.array_equal(ld_a, ld_b)))
