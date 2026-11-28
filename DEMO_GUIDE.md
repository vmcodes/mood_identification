# DEMO_GUIDE.md: how to show a working demo of the project

Two demos, both **live, on the CPU, with no training and no new packages**. They load the models and data the project already produced, so they show the real work, not a mock-up.

| Demo | File | What it shows | Time |
|---|---|---|---|
| **Demo 1** | `src/demo.py` | The same face through the original and the compressed models: prediction, confidence, size, speed, on a same-dataset face (FER+) and an unseen-dataset face (RAF-DB) | about 13 s per run |
| **Demo 2** | `src/demo_steps.py` | The maths of the project step by step on one real face and the real models (grayscale, shrinking, resizing, augmentation, convolution, softmax, distillation, pruning, INT8, calibration) | about 15 s for everything |

## 0. Before the demo (one time)

Open **PowerShell** and go to the project folder, then run with the project's own Python (it has ONNX Runtime; the system Python does not):

```powershell
cd <path-to>\p1-fer-compression
.venv\Scripts\python.exe --version
```

(If you have activated the environment with `.venv\Scripts\Activate.ps1`, you can type `python` instead of `.venv\Scripts\python.exe`.)

**Requirements already on disk:** `data/processed/*.npz`, `data/raw/rafdb/` (Demo 2 reads one original RAF-DB photo) and the trained models in `runs/` (about 3.5 GB, not in git). If you copy the project to another computer, copy `runs/` and `data/` too.

**Backup plan:** run each demo once beforehand and keep the output pictures (`results/figures/demo_*.png`) and a copy of the terminal text. If the laptop misbehaves during the presentation, show those.

---

## Demo 1: `src/demo.py` (compare the models on real faces)

### What it does
1. Loads 7 models (all seed 0): ResNet-18 baseline; ResNet-18 pruned 50% + distillation; **Pipeline A** (pruned + INT8); MobileNetV2 baseline; MobileNetV2 INT8 per-tensor (the plain, damaged one); MobileNetV2 INT8 per-tensor **with our recipe** (Extra 7); Mini-Xception.
2. Prints each model's **file size** and a quick **CPU latency** (1 thread, batch 1).
3. Picks a random test face of the chosen emotion from **FER+ test** (same dataset) and from **RAF-DB test** (unseen dataset), runs every model on both, and prints the prediction and confidence (`[OK]` correct, `[XX]` wrong).
4. Saves a picture to `results/figures/`.

It uses exactly the experiments' preprocessing (`quantize.prep`), so it is the real pipeline.

### Commands

```powershell
# A. one emotion, two faces (same dataset vs unseen dataset)
.venv\Scripts\python.exe src\demo.py --emotion happy
.venv\Scripts\python.exe src\demo.py --emotion surprise --seed 1       # a different random pair of faces
.venv\Scripts\python.exe src\demo.py --emotion random --seed 5 --show  # random emotion, open the picture

# B. the per-emotion table: % correct per model on N random faces per emotion
.venv\Scripts\python.exe src\demo.py --per-emotion 20 --no-latency
```

Options: `--emotion` (neutral, happy, surprise, sad, angry, disgust, fear, random), `--seed` (which random faces), `--per-emotion N`, `--show` (open the saved picture), `--no-latency` (skip the timing, faster).

### What you should see (expected output, from our test run)

Sizes and speeds (match the report):

| Model | size | latency |
|---|---|---|
| ResNet-18 FP32 | 44.7 MB | about 4 ms |
| Pruned 50% + KD | 25.0 MB | about 2.1 ms |
| **Pipeline A (pruned + INT8)** | **6.3 MB** | **about 0.6 ms** |
| MobileNetV2 FP32 | 8.9 MB | about 0.7 ms |
| MobileNetV2 INT8 per-tensor | 2.4 MB | about 0.4 ms |
| Mini-Xception | 0.23 MB | about 0.3 ms |

`--per-emotion 20` (20 faces per emotion; seed 0): on **FER+** most emotions are 80 to 95% correct for the big models; on **RAF-DB** *neutral* and *happy* stay near 90 to 100% but **surprise is 10 to 15%, disgust about 0 to 5% and fear about 0 to 5%** for every model. That is the main finding of the project, live.

### What to say while it runs
- "These are the real trained models. The first table is file size and speed: Pipeline A is about 7 times smaller and 7 times faster than the original ResNet-18."
- "Now the same emotion, from two datasets. The model was trained on FER+ only. RAF-DB is a different source it never saw."
- "The per-emotion table shows the shift: surprise, disgust and fear collapse on the unseen dataset for every model, before and after compression. Compression does not cause this; it is a data problem."
- Point at **MbV2-pt** (plain per-tensor INT8): it is the one that loses extra accuracy; **MbV2-pt+rec** (our recipe) fixes it.

### Honest limits (say these before the professor does)
- One or a few images prove nothing statistically. The evidence is the 3-seed tables in the report; the demo only illustrates them. The per-emotion table uses a small random sample (20 faces), so numbers move a little with `--seed`.
- The latency here is a quick live timing on a possibly busy laptop. The report numbers come from an idle machine (`latency_idle.py`).
- There is **no face detector and no webcam**. The demo needs already-cropped faces such as those in the datasets; an arbitrary photo would give meaningless answers.
- Only seed 0 models are shown.

---

## Demo 2: `src/demo_steps.py` (the maths, step by step)

### What it does
It takes **one real RAF-DB face** (default: the first "happy" test photo) and walks through the project's maths, printing every number and checking each one against the library:

| Part | Topic | What is printed |
|---|---|---|
| 1 | Colour to grayscale | `L = 0.299R + 0.587G + 0.114B` on a real pixel; matches PIL |
| 2 | 100×100 to 48×48 | PIL's BOX filter: equal-weight average of the input pixels inside the window; hand calculation matches PIL on all 2,304 pixels (within rounding) |
| 3 | /255, bilinear resize to 64×64, normalise | the four neighbours, the two blends, our value vs PyTorch (difference about 1e-8); proves it equals the experiments' pipeline |
| 4 | Augmentation | flip, rotation (cos and sin), brightness and contrast examples; saves `results/figures/demo_steps_augmentation.png` using the project's own `gpu_augment` |
| 5 | One convolution | a real 3×3 patch times a vertical-edge filter, summed, vs PyTorch; ReLU |
| 6 | Softmax and cross-entropy | real logits from the trained ResNet-18; probabilities; loss; temperature T=1 vs T=4 |
| 7 | Distillation loss | real teacher (ResNet-18 seed 2) and a real student: KL, soft term, hard term, total |
| 8 | L1 pruning | real filter scores of `layer1.0.conv1`; weakest vs strongest; what 50% removes |
| 9 | INT8 quantization | scale and zero-point example; then the **real MobileNetV2 layer with a 1,640× range**: per-tensor turns 5 of 32 channels into all zeros, per-channel turns 0 |
| 10 | Calibration | ECE from saved logits: FER+ 0.103 to 0.015, RAF-DB 0.251 to 0.145 with T = 2.15; accuracy unchanged |

### Commands

```powershell
.venv\Scripts\python.exe src\demo_steps.py                      # all 10 parts, default face
.venv\Scripts\python.exe src\demo_steps.py --part 9             # only part 9 (the key INT8 finding)
.venv\Scripts\python.exe src\demo_steps.py --part 4 --show      # augmentation, and open the picture
.venv\Scripts\python.exe src\demo_steps.py --emotion fear --index 3 --part 6    # another face: the 4th RAF-DB "fear" test photo
```

Options: `--part N` (1 to 10; 0 or omitted = all), `--emotion` (the emotion of the RAF-DB face), `--index` (which face of that emotion, 0 = first), `--show` (open the saved picture).

### Run it like a notebook
The file has `# %%` cell markers. Open `src/demo_steps.py` in VS Code (with the Python extension) and use "Run Cell" on each `# %%` block, or type in the terminal `.venv\Scripts\python.exe -i src\demo_steps.py --part 3`. (Jupyter itself is not installed in this environment, so there is no `.ipynb` file; the script does the same job.)

### What to say
- Part 3: "These are the same operations the experiments use. I recomputed one pixel by hand and PyTorch gives the same number to eight decimals."
- Part 6 with a hard face (`--emotion fear --index 3`): "The model gives only 5.7% to the true class, so the loss is large (2.87)."
- Part 7: "The student learns from both the true label and the teacher's soft answers; this is the exact loss from `train.py`."
- Part 9: "This is the reason plain per-tensor INT8 hurts MobileNetV2: one scale for the whole layer rounds 5 of 32 channels to zero; per-channel scales keep all of them."

### Honest limits
- The "student" in part 7 is an untouched baseline MobileNetV2, used to show the formula on real numbers; it is not a student trained with distillation.
- Part 9 uses a symmetric 8-bit simulation of the rounding on the batch-norm-folded weights; ONNX Runtime's real INT8 model is slightly different in details, but the effect (channels rounded to zero) is the same one measured in `results/weight_ranges.csv`.
- Part 10 uses the seed-0 model; the report's 0.106 and 0.016 are 3-seed means.

---

## Suggested 5-minute demo script

1. **(30 s)** `src\demo.py --emotion happy`: show sizes and speeds, all models right on both datasets.
2. **(60 s)** `src\demo.py --emotion surprise --seed 1`: same emotion, unseen dataset, models go wrong or unsure.
3. **(90 s)** `src\demo.py --per-emotion 20 --no-latency`: the table: surprise, disgust, fear collapse on RAF-DB.
4. **(60 s)** `src\demo_steps.py --part 9`: why per-tensor INT8 breaks MobileNetV2.
5. **(30 s)** `src\demo_steps.py --part 4 --show`: what augmentation does to a face.
6. **(30 s)** `python src\audit_numbers.py`: "179 claims checked, 0 mismatches".

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| `ModuleNotFoundError: onnxruntime` | You are using the system Python. Use `.venv\Scripts\python.exe`. |
| `FileNotFoundError ... model.onnx` | The `runs/` folder is missing (it is not in git). Copy it back from the original computer. |
| `FileNotFoundError ... DATASET/test` (Demo 2) | `data/raw/rafdb/` is missing; Demo 2 reads one original RAF-DB photo. |
| Latency numbers look high | Other programs are running. Close them, plug in the laptop, or add `--no-latency`. |
| The picture does not open | Use `--show`, or open `results\figures\demo_*.png` yourself. |
| A run takes much longer than 15 s | The first run loads files from disk; the second is faster. |
