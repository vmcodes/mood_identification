# Week 1 review (done 2026-11-01, Day 1 of the compressed timeline)

## Done
- Environment (PyTorch 2.14.1+cu130, ONNX Runtime 1.31.1), RTX 3050 4 GB working.
- RAF-DB (Kaggle copy) and FER2013 + FER+ downloaded; both converted to 48×48 grayscale `.npz`; class mapping verified.
- FER+ 7-class file: 33,500 images (Train 26,778 / Val 3,372 / Test 3,350). Duplicate flag added (8% of val/test also in train).
- GPU data loaders + augmentation (0.39 s/epoch), metrics (acc, macro-F1, recall, confusion, ECE), profiler, run-and-save routine.
- Mini-Xception (56,951 learned params; 58,423 incl. batch-norm statistics) and `train.py`. Overfit-128 check passed (100%).
- First baseline: `runs/mini_xception_base_s0`.

## First baseline (Mini-Xception, seed 0, best epoch 33 of 40)
| Set | Accuracy | Macro-F1 | ECE | De-duplicated acc |
|---|---|---|---|---|
| FER+ val | 80.6% | 0.675 | 0.024 | 80.2% |
| FER+ test | 79.2% | 0.657 | 0.032 | 78.3% |
| RAF-DB test (unseen) | 66.6% | 0.454 | 0.149 | – |

- Majority-class floor: 36.8% val / 34.8% test. Shift gap (FER+ test − RAF-DB) ≈ 12.5 points.
- Per-class recall FER+ → RAF-DB: neutral 0.86 → 0.88, happy 0.86 → 0.85, surprise 0.88 → **0.18**, sad 0.51 → 0.56, angry 0.75 → 0.64, disgust 0.18 → **0.00**, fear 0.40 → **0.14**.
- RAF-DB surprise is mostly predicted as neutral (168 of 329). Happy and neutral are right, so the label mapping is not the cause; it looks like genuine shift (tighter crops, different annotation).
- Size/speed: 10.8 M FLOPs, 0.23 MB ONNX, 0.40 ms CPU latency (1 thread).
- Training cost: ~7–8 s/epoch, 317 s for 40 epochs.

## Surprises / problems
- Parameter count 58,423 (with BN statistics) is close to the paper's ~60k, so the architecture is plausible; still compare the layers with Figure 3 of Paper 2.
- Epoch time (7–8 s) is dominated by GPU kernel launches for the tiny network, not data loading.
- Earlier bugs (split dtype, duplicate rows, CPU augmentation speed, `profile.py` name) are logged in `DECISIONS.md`.

## Next
Day 2: ResNet-18 and MobileNetV2, 9 baseline runs, baseline table, per-class plot, teacher choice, read Paper 6.
