# DECISIONS.md (project log)

Date · decision · why. Newest at bottom. The fuller log is in `../DECISIONS.md`.

## Hardware (recorded 2026-10-28, Step 1.3)
| Item | Value |
|---|---|
| CPU | 11th Gen Intel Core i7-11800H @ 2.30 GHz, 8 cores / 16 threads |
| CPU INT8 flags | avx2, avx512f, **avx512vnni** present → fast INT8 dot products possible |
| RAM | 15.7 GB |
| GPU | NVIDIA GeForce RTX 3050 Laptop, 4 GB VRAM (training); Intel UHD also present (unused) |
| Driver / CUDA | NVIDIA 592.00, CUDA 13.1 |
| OS | Windows 11 Home Single Language 10.0.26200 |
| Python | 3.11.4 (venv `.venv`) |
| PyTorch | 2.14.1+cu130, torchvision 0.29.1, onnxruntime 1.31.1 |
| Power plan | "Turbo" (re-check plugged in + best performance before latency runs) |

## Class mapping (verified 2026-10-28 from class sizes and 8 sample faces per folder)
Project classes: 0 neutral, 1 happy, 2 surprise, 3 sad, 4 angry, 5 disgust, 6 fear.

| RAF-DB folder / csv label | Emotion | Project class |
|---|---|---|
| 1 | surprise | 2 |
| 2 | fear | 6 |
| 3 | disgust | 5 |
| 4 | happy | 1 |
| 5 | sad | 3 |
| 6 | anger | 4 |
| 7 | neutral | 0 |

As an array: `RAF_TO_PROJECT = {1: 2, 2: 6, 3: 5, 4: 1, 5: 3, 6: 4, 7: 0}`. RAF-DB: train 12,271 / test 3,068 (100×100 RGB aligned crops). FER+ column order in the vote file matches project classes exactly (neutral, happiness, surprise, sadness, anger, disgust, fear).

## Conventions
- FLOPs counted with fvcore: 1 multiply-add = 1 FLOP (same as Paper 3).
- Latency: ONNX Runtime CPU, batch 1, 1 thread, 50 warm-up + 500 runs, median and p95; no training running at the same time.
- Batch size 128; drop to 64 if the 4 GB GPU runs out of memory.

## Log
| Date | Decision | Why |
|---|---|---|
| 2026-10-28 | Use RAF-DB from Kaggle mirror | Avoid approval wait; verify labels |
| 2026-10-28 | Git identity: global (`vmcodes`) | User choice |
| 2026-10-28 | PyTorch cu130 build | Matches driver CUDA 13.1 |
