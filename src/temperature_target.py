"""Extra 3: can a few labelled target-domain images repair calibration under shift?

One temperature T per model, fitted on (a) FER+ validation (the source domain, as in calibration.py) or (b) n labelled images from the RAF-DB TRAIN split
(never the test split), then applied to the RAF-DB test split. Only T (one number) uses target labels; no weights change.
n in {50, 200, 1000, all 12,271}; for n < all, 10 random draws per model (mean over draws and seeds reported).
Usage: python src/temperature_target.py -> results/temperature_target.csv, results/temperature_target_runs.csv
"""
import json

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax

from calibration import fit_T
from data import ROOT
from evaluate import ece
from models import build_model, input_channels
from quantize import prep

CONFIGS = ["resnet18_base", "mbv2_base", "mbv2_kd_T4_a0.7", "mini_xception_base", "mini_xception_kd_T2_a0.3", "resnet18_p50skip_kd",
           "resnet18_p50uniform_scratch_kd", "resnet18_p70uniform_kd"]
SIZES = [50, 200, 1000, None]
DRAWS = 10


def load_model(run):
    cfg = json.loads((run / "config.json").read_text())
    if cfg.get("prune_ratio", 0) > 0:
        from prune import build_pruned
        m = build_pruned(cfg["prune_ratio"], cfg["prune_rule"], cfg["prune_mode"], cfg["seed"], cfg["teacher"] if cfg["method"] == "kd" else "auto")
    else:
        m = build_model(cfg["model"])
    m.load_state_dict(torch.load(run / "best.pt"))
    ch = 3 if cfg.get("prune_ratio", 0) > 0 else input_channels(cfg["model"])
    return m.cuda().eval(), ch


@torch.no_grad()
def logits_of(model, X, ch):
    x = torch.from_numpy(prep(X, ch))
    return torch.cat([model(x[i:i + 256].cuda()).float().cpu() for i in range(0, len(x), 256)]).numpy()


def main():
    raf = np.load(ROOT / "data/processed/rafdb_48.npz")
    tr, te = raf["split"] == "train", raf["split"] == "test"
    Xtr, ytr, Xte, yte = raf["X"][tr], raf["y"][tr], raf["X"][te], raf["y"][te]
    rng = np.random.default_rng(0)
    rows = []
    for cfg in CONFIGS:
        for s in (0, 1, 2):
            run = ROOT / "runs" / f"{cfg}_s{s}"
            model, ch = load_model(run)
            l_tr, l_te = logits_of(model, Xtr, ch), logits_of(model, Xte, ch)
            # sanity: test logits equal the logits saved at the end of training (GPU rounding aside)
            ref = np.load(run / "logits_test_rafdb.npy")
            assert (l_te.argmax(1) == ref.argmax(1)).mean() > 0.999, run
            Tv = fit_T(np.load(run / "logits_val.npy"), np.load(run / "labels_val.npy"))
            r = dict(config=cfg, seed=s, ece_none=ece(softmax(l_te, 1), yte), T_ferplus_val=Tv, ece_T_ferplus_val=ece(softmax(l_te / Tv, 1), yte))
            for n in SIZES:
                es, Ts = [], []
                for _ in range(1 if n is None else DRAWS):
                    idx = np.arange(len(ytr)) if n is None else rng.choice(len(ytr), n, replace=False)
                    T = fit_T(l_tr[idx], ytr[idx]); Ts.append(T); es.append(ece(softmax(l_te / T, 1), yte))
                key = "all" if n is None else str(n)
                r[f"T_raf_{key}"] = float(np.mean(Ts)); r[f"ece_T_raf_{key}"] = float(np.mean(es)); r[f"ece_T_raf_{key}_sd"] = float(np.std(es))
            rows.append(r); print(cfg, s, round(r["ece_none"], 3), "->", round(r["ece_T_ferplus_val"], 3), "(FER+ T)", round(r["ece_T_raf_all"], 3), "(RAF-DB T)", flush=True)
    df = pd.DataFrame(rows); df.to_csv(ROOT / "results" / "temperature_target_runs.csv", index=False)
    cols = ["ece_none", "ece_T_ferplus_val", "ece_T_raf_50", "ece_T_raf_200", "ece_T_raf_1000", "ece_T_raf_all", "T_ferplus_val", "T_raf_all"]
    t = df.groupby("config", sort=False)[cols].mean(); t.to_csv(ROOT / "results" / "temperature_target.csv")
    pd.set_option("display.width", 250)
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
