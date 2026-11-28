# Recipe: "if you need X, use Y" — only what our numbers show (3 seeds; `results/master_results.csv`, CPU latency batch 1, 1 thread, ONNX Runtime)

| If you need | Use | Evidence (FER+ test / RAF-DB / size / latency) | Caveat |
|---|---|---|---|
| Highest in-dataset accuracy at low cost | ResNet-18 → prune 50% (skip layer2.0 and layer3.0) → KD fine-tune → INT8 per-channel | 83.7 / 67.4 / 6.3 MB / 0.61 ms (baseline ResNet-18: 83.0 / 67.2 / 44.7 MB / 4.14 ms) | gap 16.3 vs 15.8: not distinguishable from baseline |
| Best accuracy on the *unseen* dataset | 50% (uniform) ResNet-18 architecture trained from scratch with KD, then INT8 | 83.3 / 69.0 / 5.8 MB / 0.55 ms; smallest ResNet-18-family gap (14.3) | trained 40 epochs vs 15 for fine-tuning, so the schedules differ; one training recipe tested |
| Fastest model with decent accuracy | MobileNetV2 + KD + INT8 per-channel | 82.9 / 66.3 / 2.6 MB / 0.38 ms | RAF-DB 0.7 pt below its FP32 KD model; never use per-tensor (RAF-DB −3.6 pt vs FP32 baseline) |
| Smallest file | Mini-Xception + KD (+ INT8 for 0.12 MB) | 79.6 / 66.8 / 0.23 MB, INT8 79.4 / 66.5 / 0.12 MB | about 4 pts lower FER+ than the large models |
| Fastest possible on this CPU | Mini-Xception + KD in FP32 | 79.6 / 66.8 / 0.23 MB / 0.32 ms | INT8 is *slower* here (0.62 ms): quantize/dequantize overhead dominates a 10-MFLOP net |
| Cheap accuracy gain for a small student | Distil from ResNet-18 (T and α barely matter in the grid) | MobileNetV2 FER+ +1.1, RAF-DB +2.6; Mini-Xception FER+ +1.0, RAF-DB +0.5 | KD raises ECE on both datasets |
| Safe size reduction of ResNet-18 | Prune ≤ 50% with KD fine-tune; INT8 per-channel on top | 50%: ≈0 loss on both datasets; INT8: ≤ 0.2 pt change | 70% pruning costs about 2 pts on both datasets and hurts angry/fear on RAF-DB most |
| Avoid | Per-tensor INT8 on MobileNetV2; pruning layer2.0 at a uniform rate | per-tensor: FER+ −2.0, RAF-DB −3.6, gap +1.6; layer2.0 at 30%: −6.9 pt validation before fine-tuning | depthwise channel ranges > 100× explain the first |
| Calibrated confidence on new data | None of the tested models | RAF-DB ECE 0.15–0.26 everywhere; temperature scaling fitted on FER+ reaches only 0.13–0.19 | calibrate on data from the deployment domain |

What compression did **not** fix, for any model: surprise, disgust and fear recall on RAF-DB (about 0.2, 0.02, 0.1).
