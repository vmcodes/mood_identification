# The Complete Beginner's Guide to the P1 Project
## "Compressing facial-expression models: what distillation, pruning and INT8 quantization cost under dataset shift"

**Authors:** Vedang Mangrulkar and Madina Gowtham Kumar. **Supervisor:** Prof. Rina Maiti.
**Purpose of this file:** after reading it you should be able to explain every step we took, every file we made, every command, every formula and every result, and answer a professor's questions, even very basic ones.
**Language:** simple. Every technical word is explained the first time it appears. A glossary is at the end (Section 24).
**Where the facts come from:** the project's own files (`PROGRESS.md`, `DECISIONS.md`, `FLOW.md`, `COMMANDS.md`, `TIMELINE_1_14_NOV.md`, `PROJECT_EXPLAINED.md`, the report, the notes, the source code, the results CSVs). Numbers are copied from those files.
**State of the project when this was written:** all experiments and the report are finished; Paper 6 notes and the reference check were done in the latest session; the deadline is now **24 Nov 2026**.

---

## Contents

1. The project in plain words (one page)
2. Background from zero: the ideas you need first
3. Software and tools: what we used and why
4. The plan and the timeline, and how we followed them
5. Step-by-step history of everything we did
6. The datasets in detail
7. What we did to the images, with the mathematics
8. How a model decides: the maths of a CNN
9. The three models
10. How training works, with the mathematics
11. Compression tool 1: knowledge distillation
12. Compression tool 2: pruning
13. Compression tool 3: INT8 quantization
14. Combined pipelines
15. How we measure everything (metrics and statistics)
16. The results
17. The seven extra experiments
18. Every file and folder: what it is for
19. The code flow, from start to end
20. Every command you should know
21. Problems we hit and how we fixed them
22. Limitations and honest caveats
23. Questions a professor may ask, with answers
24. Glossary
25. Where we are now and what is left

---

# 1. The project in plain words (one page)

**The task.** Show a computer a picture of a face. It must say which of **7 emotions** the face shows: neutral, happy, surprise, sad, angry, disgust, fear. This is called **facial expression recognition (FER)**. The official title is "Mood identification using facial image".

**The problem.** Models that are accurate are usually **big and slow**. Small models are fast but are usually less accurate. To run on a phone or a cheap device, a model has to be small. There are three standard tricks to make a model small:

| Trick | One-line meaning |
|---|---|
| **Knowledge distillation** | A big "teacher" model teaches a small "student" model by letting it copy the teacher's soft answers. |
| **Pruning** | Cut out the weakest parts of a network (here: whole filters), then train a little more to recover. |
| **INT8 quantization** | Store the model's numbers as 8-bit whole numbers instead of 32-bit decimals. The file becomes about 4 times smaller. |

**The gap in the literature.** Papers say "our compressed model is still accurate", but they usually test on the **same dataset** used for training. In real life, faces come from different cameras, lighting and people. A model that does well on one dataset often does worse on another. This is called **dataset shift**. Nobody had systematically checked whether compression makes this worse for facial expressions.

**Our question.**
1. Does compression **widen the gap** between same-dataset accuracy and unseen-dataset accuracy? (We call this gap the **shift gap** = accuracy on FER+ test minus accuracy on RAF-DB test.)
2. **Which emotions break first?**
3. How do the three tricks combine in size, speed and accuracy?

**What we did, in one paragraph.** We trained three models of different sizes (ResNet-18 = big, MobileNetV2 = medium, Mini-Xception = tiny) on a dataset called FER+. We compressed them with each trick alone and in combinations. We tested every model on two test sets: the held-out part of FER+ (same dataset) and RAF-DB (a different dataset the model never saw). We also measured file size, number of calculations, speed on a CPU, accuracy for each emotion, and how trustworthy the model's confidence is. We ran everything with three random seeds, never chose any setting using a test set, and kept the raw outputs so any number can be recomputed.

**The answer in four lines.**
1. For ResNet-18, pruning half of its filters plus INT8 quantization does **not** widen the shift gap. The model becomes about **7 times smaller and 7 times faster** (44.7 MB to 6.3 MB, 4.14 ms to 0.61 ms) with no loss in accuracy.
2. The exception is **MobileNetV2 with per-tensor INT8**: it loses accuracy because some channels have tiny weights that one shared scale cannot represent. It lost more on RAF-DB, but the reverse-direction experiment shows that the extra loss follows the *RAF-DB images* (soft, low-contrast), not the "unseen" role.
3. **Distillation** adds about 1 point on FER+ and, for MobileNetV2, narrows the gap.
4. Whatever the compression, **surprise, disgust and fear collapse on the unseen dataset**, and models become over-confident there. Compression neither causes nor fixes this; it is a data problem.

**A bonus.** We also built and tested a training recipe (equalise the weights, then fine-tune with the 8-bit rounding already inside the training loop) that removes the per-tensor INT8 loss for MobileNetV2.

---

# 2. Background from zero: the ideas you need first

If you already know machine learning, skim this section. If not, read it slowly; everything later depends on it.

## 2.1 What is machine learning?
Normally a programmer writes rules ("if the mouth corners go up, the face is happy"). For faces, the rules are too complicated to write. In **machine learning** we instead show the computer thousands of **examples** with the right answers, and it finds the rules by itself.

## 2.2 What is a neural network?
A neural network is a long chain of simple calculations. Each calculation takes numbers in, multiplies them by stored numbers called **weights**, adds them up, and passes the result on. Millions of weights together can represent very complicated rules. The weights start random (or from a good starting point, see "transfer learning") and **training** adjusts them so that the answers become right.

## 2.3 What is an image to a computer?
A computer does not "see". A picture is a **grid of numbers**. A 48×48 grayscale image is 48 rows × 48 columns = 2,304 numbers. Each number is a brightness from 0 (black) to 255 (white). A colour image has three such grids (red, green, blue). Everything we do to images (resize, flip, brighten) is arithmetic on these numbers.

## 2.4 What is classification?
Classification means picking one label from a fixed list. Here: one of 7 emotions. The network ends with 7 numbers (one per emotion, called **logits**). The biggest number is the prediction.

## 2.5 What is a CNN (convolutional neural network)?
A CNN is a network designed for images. Instead of looking at all pixels at once, it slides small windows (called **filters** or **kernels**, for example 3×3) over the image to detect local patterns: first edges, then corners, then eyes and mouths, then whole expressions. The same small filter is reused everywhere, so the model has far fewer weights than a network that connects every pixel to every neuron.

## 2.6 What is training, and what are epochs, batches and loss?
- **Loss:** a single number telling how wrong the model is. Lower is better.
- **Training:** repeat many times: show some images, compute the loss, work out how to nudge every weight so the loss goes down (this uses calculus and is called **backpropagation** / "gradients"), and nudge the weights.
- **Batch:** a group of images processed together (we use 128).
- **Epoch:** one full pass over the whole training set.
- **Optimiser:** the rule for how to nudge the weights (we use AdamW).
- **Learning rate:** how big each nudge is.

## 2.7 What are train, validation and test sets?
- **Training set:** the examples the model learns from.
- **Validation set:** examples the model does **not** learn from. We use them while building the model to choose settings (which epoch to keep, which hyper-parameters). Because we make choices with it, its score is slightly "used up".
- **Test set:** examples kept completely hidden until the end. It gives the honest score. **Golden rule of this project: never make any choice using a test set.**

## 2.8 What is overfitting?
If a model memorises the training images instead of learning the general pattern, it scores very high on training data and low on new data. Remedies we use: data augmentation, weight decay, early stopping, and validation-based checkpoint choice.

## 2.9 What is transfer learning?
Instead of starting with random weights, start with weights already trained on a huge dataset (ImageNet: over a million photos of everyday objects). The early layers (edges, textures) are useful for faces too. We then **fine-tune** (continue training) on our faces. We do this for ResNet-18 and MobileNetV2. Mini-Xception is trained from scratch (random start).

## 2.10 What is dataset shift?
A model learns the quirks of its training data: camera type, crop tightness, lighting, who the people are, even how the annotators labelled. When the test data comes from another source, the quirks differ and accuracy drops. This is dataset shift (also called domain shift). It is the central idea of the project.

## 2.11 What is a GPU and what is a CPU?
- **CPU:** the general processor in the laptop. Good at one task at a time.
- **GPU:** the graphics processor (RTX 3050). It has thousands of small cores and does the same arithmetic on many numbers at once, so it is much faster for neural network **training**.
- We train on the GPU, but we **measure speed on the CPU** (batch of one image, one thread) because phones and small devices behave more like a CPU.

## 2.12 What are parameters, FLOPs, file size and latency?
- **Parameters:** how many weights the model has. This decides memory and file size.
- **FLOPs:** how many multiply-add operations one image needs. In this project 1 multiply-add = 1 FLOP (the same convention as Paper 3). It measures computation.
- **File size (MB):** how big the saved model is.
- **Latency (ms):** real time for one image. It depends on more than FLOPs (memory movement, software efficiency), so **fewer FLOPs does not guarantee a faster model**. That is why we measure all of them.

## 2.13 What is a random seed?
Computers produce "random" numbers with a formula that starts from a **seed** number. The same seed gives the same sequence, so a result can be repeated exactly. Different seeds give different random starting weights and different data order. We run each experiment with **seeds 0, 1 and 2** to see how much results wobble just by chance. If two methods differ by less than that wobble, we do not call the difference real.

## 2.14 What are logits, softmax and probabilities? (short version; maths in Section 8)
Logits are the 7 raw output scores. **Softmax** converts them into 7 probabilities that are positive and add up to 1. The biggest probability is the prediction, and its value is the model's **confidence**.

---

# 3. Software and tools: what we used and why

**Your professor may ask "which software did you use and why this and not another?" Here is the full answer.**

## 3.1 Programming language and environment

| Tool | What it is | Why we used it |
|---|---|---|
| **Python 3.11.4** | The programming language | Standard language for machine learning; all libraries below exist for it; easy to read. |
| **Virtual environment (`.venv`)** | A private folder of installed packages for this project only | Keeps the project's package versions separate from other software, so results are reproducible and nothing breaks. Created with `python -m venv .venv`. |
| **pip** and **`requirements.txt`** | Package installer and a list of exact versions | Anyone can recreate the same environment. |
| **PowerShell** | The Windows command line | The machine runs Windows 11. The original plan used Linux-style (bash) commands, so we translated them. |
| **Git** | Version control (saves snapshots called commits) | Lets us go back to any earlier state and prove what was done when. The pre-registration of Extra 7 was committed *before* the experiment ran, which proves we did not adjust the success criterion afterwards. There is no remote (nothing is uploaded). Identity: `vmcodes`. |

## 3.2 The deep-learning and data libraries

| Library | What it does | Why this one |
|---|---|---|
| **PyTorch 2.14.1 (CUDA 13.0 build)** | Builds and trains neural networks, runs on the GPU | The most widely used research framework; has pretrained ResNet-18 and MobileNetV2; automatic gradients; the CUDA build matches the laptop's driver (CUDA 13.1). |
| **torchvision** | Ready-made models (ResNet-18, MobileNetV2) with ImageNet weights, plus image tools | Gives us the pretrained starting points (transfer learning). |
| **NumPy** | Fast arrays of numbers | Images and results are stored as arrays; also stores the processed datasets in `.npz` files. |
| **pandas** | Tables (data frames) | Reads and writes the CSV tables of results; aggregates run results. |
| **scikit-learn** | Standard ML utilities | Used for metrics such as macro-F1 and confusion matrices. |
| **SciPy** | Scientific functions | Used in `calibration.py`, `temperature_target.py`, `stress_test.py` and `input_props.py` (for example the optimiser that finds the best temperature, and image filtering). |
| **matplotlib** | Plotting | All figures (heatmaps, Pareto plots, reliability diagrams). |
| **Pillow (PIL)** | Reads and resizes images | Loads RAF-DB JPEGs, converts to grayscale, shrinks to 48×48 (`prep_rafdb.py`); also used for JPEG compression in the stress test. |
| **seaborn, OpenCV, tqdm, PyYAML** | Extra plotting / image / progress-bar / config helpers | Installed in the environment (see `README.md`), but none of the `src/` files imports them; they are optional conveniences. |
| **fvcore** | Counts FLOPs of a PyTorch model | Gives exact multiply-add counts in the convention we chose. |
| **ONNX** | A portable model file format (`.onnx`) | A trained PyTorch model is exported to ONNX so that a different engine can run it and so it can be quantized. |
| **ONNX Runtime 1.31.1** | An engine that runs ONNX models, fast on CPU, with built-in INT8 quantization tools | We needed (a) a fair CPU speed test and (b) a mature INT8 tool. ONNX Runtime provides both. It supports **static quantization in QDQ format**, per-channel and per-tensor scales, and uses the CPU's fast integer instructions (our CPU has AVX-512 VNNI). |
| **Kaggle CLI** | Downloads datasets from Kaggle | Used for RAF-DB and FER2013. You did the login and rules acceptance yourself; the token lives in `.env`, which is git-ignored and never shown. |
| **pandoc** | Converts Markdown to Word/HTML | Makes `report.docx` and the HTML used for the PDF. |
| **Microsoft Edge (headless)** | A browser run without a window | Prints the HTML to `report.pdf`. |

## 3.3 Why PyTorch + ONNX Runtime and not something else?
- **Why not TensorFlow?** PyTorch is more common in current research and its pretrained models are easy to load. Either would work; it is a choice, not a necessity.
- **Why export to ONNX instead of timing PyTorch directly?** PyTorch's own quantization tooling has changed a lot between versions (this was a risk flagged in `CLAUDE.md`: "verify every library API"). ONNX Runtime is a stable, deployment-style engine, which makes the speed numbers closer to what a real application would see.
- **Why static quantization (not dynamic)?** Static quantization fixes the activation ranges ahead of time using calibration images. This allows the fully integer path to run quickly and is the method described in the quantization paper (Jacob et al.).
- **Why QDQ format?** "Quantize–Dequantize" is the representation ONNX Runtime recommends for convolutional networks on CPU. The model stores explicit quantize and dequantize nodes, and the runtime fuses them.

## 3.4 Hardware
Laptop with an **Intel i7-11800H CPU** (has AVX-512 VNNI), **15.7 GB RAM**, **NVIDIA RTX 3050 Laptop GPU with 4 GB** memory, **Windows 11**. A batch of 128 images fits in 4 GB; if it did not, we would use 64. No external hardware was used (software-only project).

---

# 4. The plan and the timeline, and how we followed them

## 4.1 The documents that drive the work
- **`P1_Complete_Step_by_Step_Project_Plan.md`**: the master plan (8 weeks, steps numbered 1.1, 1.2, ... 2.7 ..., S3, S4 ...). The source of truth.
- **`TIMELINE_1_14_NOV.md`**: the same plan squeezed into **14 days (1 to 14 Nov 2026)**, about 5 hours per day, with "gates" (checkpoints) and a list of what to cut if behind.
- **`CLAUDE.md`**: the working rules (never choose with test sets; same pipeline for all models; save logits; change one thing at a time; verify libraries; explain each step first and wait for go-ahead).
- **`DECISIONS.md`**, **`PROGRESS.md`**, **`FLOW.md`**, **`COMMANDS.md`**: our running logs.

## 4.2 The timeline (what was planned for each day)

| Day | Theme | Planned output |
|---|---|---|
| 1 | Mini-Xception model, training code, first baseline | first trained model with saved logits |
| 2 | All 9 baselines, baseline table, choose teacher | `baseline_table.csv`; **Gate A** (baselines sane?) |
| 3 | Distillation code and start the grid | tested KD loss; grid running |
| 4 | KD grid, pick settings, 3-seed finals | `kd_grid.csv`, `kd_final.csv`, heatmaps; **Gate B** (does KD beat baseline?) |
| 5 | Pruning: sensitivity analysis and implementation | working `prune.py`, sensitivity plot |
| 6 | Pruning: fine-tune, finals, controls | `pruning_table.csv` |
| 7 | INT8 quantization | `quant_table.csv`, weight-range figure |
| 8 | **Gate C** (go/no-go), combined pipelines A, B, C | pipelines trained |
| 9 | Master table, shift-gap analysis, calibration | `master_results.csv`, findings list |
| 10 | Per-class, Pareto, figures, Paper 7; **Gate D: freeze experiments** | 8 figures, recipe table |
| 11 | Write the report (method, results, related work) | report draft 1 |
| 12 | Finish report, README, slides | report v2, slides v1 |
| 13 | Rehearsal, Q&A, numbers audit | final report and slides |
| 14 | Buffer, submit, extras if ahead | submission |

## 4.3 How we followed it
- **Every planned day was done in the planned order**, including all four gates. The "Day N" labels in `PROGRESS.md` are plan days, not calendar days: the work moved faster than the calendar, so **all of Days 1 to 12 (and then seven extra experiments) were finished by 2 Nov 2026**, twelve days before the 14 Nov deadline. (The deadline has since moved to 24 Nov.)
- **Gate A** (Day 2): baselines sane (ResNet-18 beat Mini-Xception, seeds within about 1 point), so we continued.
- **Gate B** (Day 4): KD students beat their hard-label baselines, so we continued.
- **Gate C** (Day 8): baselines, KD, pruning and INT8 each existed for at least one model; RAF-DB results existed; the results table was built by script, so "go".
- **Gate D** (Day 10): experiments **frozen**. The main tables never changed after this day.
- **Daily routine** (timeline Section 4): after each day, write 3 lines in `PROGRESS.md`, commit, and update `DECISIONS.md` if a choice was made. This was followed (there are 18 commits; the last is tagged `v0.9-pre-submission`).
- **Timeline "extras" list** (ensemble teacher, human-vote soft labels, stress test, resolution ablation, quantization-aware training): we did the **stress test** (Extra 4). We **chose not to do** the others, and instead added seven experiments (Section 17) that answered doubts that appeared during the analysis. These were run after the freeze and have their own run names (`extra_*`, `rev_*`, `cle_*`, `m6_*`), so they changed none of the frozen tables.
- **Plan Step 2.7 (Paper 6)** was the one reading task left open. It was completed in the latest session (notes in `notes/paper6_kd_fer.md`).
- **Still to do from the timeline's "definition of done":** rehearse the talk and make the final git tag (see Section 25).

---

# 5. Step-by-step history of everything we did

This is the story in order. Each step says **what** we did, **why**, and **what came out**. Steps 1.1 to 1.19 use the plan's own numbers; from Phase 2 on, the step labels (2.1, 3.1, ...) are this guide's own numbering for readability, not the plan's.

## Phase 0: Choosing the project (before any code)

**Step 0.1: Literature scan.** We read surveys and papers on lightweight FER, distillation, noisy labels and CLIP. Result: 5 gaps and 5 candidate problems (P1 to P5).
**Step 0.2: Choose P1.** P1 = "compression + cross-dataset audit". It is the best balance between safe and worthwhile and needs only basic papers. P5 was kept as fallback.
**Step 0.3: Paper study guides.** We wrote guides `01` to `04` for the four core papers:
1. Hinton, Vinyals, Dean (2015): knowledge distillation.
2. Arriaga et al. (2017): Mini-Xception.
3. Li et al. (2017): pruning filters.
4. Jacob et al. (2018): INT8 quantization.
**Step 0.4: Reading list of 7 papers.** Papers 5 (EmoXNetLite), 6 (the 2023 FER distillation paper) and 7 (a 2026 FER survey) were added. A 2026 improved Mini-Xception paper was dropped from the count (the original 2017 paper replaced it).
**Step 0.5: Write the plan.** First an 8-week plan, then the detailed step-by-step plan.
**Step 0.6: Check the hardware** (28 Oct): RTX 3050 4 GB, i7-11800H, 15.7 GB RAM. Decision: a local GPU is enough.

## Phase 1: Setup (plan Steps 1.1 to 1.19)

**Step 1.1: Project folder and git.** Created `p1-fer-compression/` with sub-folders `data/raw`, `data/processed`, `src`, `runs`, `results/figures`, `notes`, `report`, then `git init`. *Why:* a clean, version-controlled home for everything.
**Step 1.2: Python environment.** Created `.venv`, installed PyTorch (CUDA 13.0 build), torchvision, ONNX, ONNX Runtime, fvcore, scikit-learn and others, and saved `requirements.txt`. *Check:* `torch.cuda.is_available()` printed `True` and the GPU name was the RTX 3050.
**Step 1.3: Record the hardware** in `DECISIONS.md`, including that the CPU has AVX-512 VNNI (fast INT8 instructions).
**Step 1.4: Download RAF-DB** from the Kaggle mirror `shuvoalok/raf-db-dataset` (you accepted the rules and logged in). 15,339 images. Its label numbering was **verified by looking at the images** (not trusted blindly).
**Steps 1.6 to 1.8: Download FER2013 and the FER+ labels.** FER2013's `icml_face_data.csv` (35,887 rows) and Microsoft's `fer2013new.csv` (35,887 rows) were checked to be aligned row by row.
**Step 1.9: Build the clean FER+ file** (`src/prep_ferplus.py`): keep only images whose winning vote is one of our 7 classes with no tie. 33,500 images remain. Output `data/processed/ferplus_48.npz`.
**Steps 1.10 and 1.11: Look at the data.** (`src/inspect_ferplus.py`) We viewed sample faces, discovered exact **duplicates** between training and validation/test images (about 8%), and computed the majority-class baseline (always guess "neutral": 36.8% validation, 34.8% test).
**Step 1.12: Class-mapping table** from RAF-DB's folder numbers to our class order, verified.
**Step 1.14: Convert RAF-DB** to 48×48 grayscale (`src/prep_rafdb.py`) into `rafdb_48.npz`; `src/compare_datasets.py` draws a figure to check visually.
**Step 1.13: Data loaders with GPU augmentation** (`src/data.py`). The first CPU version took 17 seconds per epoch just to load data; moving augmentation onto the GPU brought it to 0.39 s.
**Step 1.15: Metrics** (`src/evaluate.py`): accuracy, macro-F1, per-class recall, confusion matrix and ECE, with 5 self-checks.
**Step 1.16: Profiler** (`src/profiling.py`): parameters, FLOPs, ONNX export and check, CPU latency. Tested on an untrained ResNet-18.
**Step 1.17: "Run a model and save everything" routine:** raw logits, labels and metrics saved for each split and reloadable.
**Step 1.18: Mini-Xception, `train.py` and the first baseline.** Mini-Xception has 56,951 parameters (the paper says about 60,000). The **overfit-128 test** passed (the model reached 100% on 128 images, proving the training code can learn). First result: seed 0, FER+ test 79.2%, RAF-DB 66.6%.
**Step 1.19: Week-1 review.** First git commit (`c9a82ae`), notes in `notes/week1.md`.

## Phase 2: Baselines (plan Day 2)

**Step 2.1: Add ResNet-18 and MobileNetV2** (ImageNet weights, new 7-class output layer, 3-channel 64×64 input).
**Step 2.2: Train 9 baselines** = 3 models × seeds 0, 1, 2 (`run_baselines.ps1`).
**Step 2.3: Baseline table** (`analysis.py baselines`): mean ± standard deviation over seeds. Seeds agree within about 1 point.
**Gate A passed:** ResNet-18 beats Mini-Xception.
**Step 2.4: Choose the teacher** using validation accuracy only: ResNet-18 seed 2 (`resnet18_base_s2`, validation 84.76%). Recorded in `DECISIONS.md` and `results/teacher.txt`.
**Step 2.5: Per-class recall plot.** Shows that on RAF-DB, surprise, disgust and fear collapse in all models.

## Phase 3: Distillation (Days 3 and 4)

**Step 3.1: Write the distillation loss** (`kd_loss` in `train.py`) with 5 unit tests (details in Section 11).
**Step 3.2: Skim Paper 5** (EmoXNetLite): it distils an ensemble in-dataset but never tests cross-dataset or reports size/latency. Notes in `notes/paper5_emoxnetlite.md`.
**Step 3.3: Pilot run**, then the **24-run grid** (2 students × T ∈ {1,2,4,8} × α ∈ {0.3,0.5,0.7}, seed 0) with `run_kd_grid.ps1`.
**Step 3.4: Choose (T, α) by validation only:** MobileNetV2: T=4, α=0.7. Mini-Xception: T=2, α=0.3.
**Step 3.5: Finals with 3 seeds** (`run_kd_finals.ps1`) and evaluation on both test sets. **Gate B passed.**
Commit `fc58b3b` covers Days 2 to 4.

## Phase 4: Pruning (Days 5 and 6)

**Step 4.1: Sensitivity analysis** (`prune.py --sensitivity`): prune one block at a time from 10% to 90% with no retraining. Finding: `layer2.0` is the most fragile.
**Step 4.2: Implement pruning** (`src/prune.py`) and prove it is exact: the pruned network equals the original with the removed filters zeroed (difference 5e-15).
**Step 4.3: Two pruning rules:** *uniform* (same % in every block) and *skip* (50% everywhere except `layer2.0` and `layer3.0`).
**Step 4.4: Fine-tune** at 30/50/70% two ways: plain labels (CE-FT) and distillation from the unpruned teacher (KD-FT), 3 seeds (`run_prune_ft.ps1`, `run_prune_more.ps1`).
**Step 4.5: Controls at 50%:** random filters instead of ℓ1 ranking, and the same small architecture trained from scratch.

## Phase 5: INT8 quantization (Days 7 and 8)

**Step 5.1: Export to ONNX and check** that ONNX Runtime reproduces PyTorch (at least 99.94% of predictions agree).
**Step 5.2: Static INT8 quantization** (`src/quantize.py`) with 300 training images for calibration, per-channel and per-tensor.
**Step 5.3: Evaluate** accuracy on all splits plus file size and latency.
**Step 5.4: Diagnose MobileNetV2** (`src/weight_range.py`): 8 of its 17 depthwise layers have channel weight ranges that differ by more than 100× (up to 1,640×).
**Step 5.5: Calibration checks:** subset, image count, MinMax/percentile/entropy: all change accuracy by at most 0.2 points, so calibration is not the cause.
**Gate C passed.**

## Phase 6: Pipelines, analysis and freeze (Days 9 and 10)

**Step 6.1: Combined pipelines A, A′, B, C and an order check** (Section 14).
**Step 6.2: Idle-machine latency** (`src/latency_idle.py`): all final latencies measured with nothing else running.
**Step 6.3: Master table** (`analysis.py master`) and **shift-gap analysis with bootstrap confidence intervals** (`analysis.py shift`).
**Step 6.4: Per-class analysis, calibration and temperature scaling** (`src/calibration.py`), figures (`src/figures.py`).
**Gate D: freeze.** From here no new experiments change the main tables.

## Phase 7: Writing (Days 11 and 12)

**Step 7.1: The report is generated by a script** (`src/build_report.py`) from `report/report_src.md` + the CSV files. Every number in the text comes from a results file.
**Step 7.2: README, `requirements.txt`, first slide deck** (13 slides, later 17).
**Step 7.3: Notes:** `notes/week6_findings.md` (9 findings), `notes/recipe.md`, `notes/paper7_survey.md`.

## Phase 8: Seven extra experiments (after the freeze)

Extra 1 schedule-matched scratch control; Extra 2 decision margins; Extra 3 temperature scaling with a few target labels; Extra 4 stress test; Extra 5 reverse direction; Extra 6 four mechanism tests for the MobileNetV2 INT8 loss; Extra 7 a pre-registered training recipe. Details in Section 17.

## Phase 9: Finishing

- **Audit:** `src/audit_numbers.py` recomputes 179 numbers quoted in slides and text from the CSVs: 0 mismatches.
- **Authors added** (2 Nov); report and slides exported to Word and PDF.
- **Latest session (Nov 2026):**
  - We reviewed the whole project to recover the history after the old account was lost.
  - **Paper 6 was read** (Lee, Kim, Lee, Applied Sciences 13(11), 6409, 2023). Notes in `notes/paper6_kd_fer.md`, a Related Work paragraph and the authors added to the reference, decisions logged.
  - **The four † references were verified** against arXiv, the CVF open-access page and the FER+ README (Barsoum 2016, Goodfellow 2013, Guo 2017, Li 2017); † marks removed.
  - The report was rebuilt, the audit re-run (179 claims, 0 mismatches) and the Word/PDF/HTML re-exported.

---

# 6. The datasets in detail

## 6.1 Three datasets, three roles

| Dataset | Role in our project | What it is |
|---|---|---|
| **FER2013** | Source of the pixels | 35,887 grayscale 48×48 face images from a 2013 Kaggle challenge, stored in `icml_face_data.csv`. One label per image; labels are noisy; contains some cartoon faces, blank faces, watermarks. |
| **FER+** | **Training, validation and same-dataset test** labels | Microsoft's relabelling of FER2013. Each image was labelled by **10 crowd workers** (file `fer2013new.csv`). |
| **RAF-DB** | **Different-dataset test** (never trained on in the main study) | "Real-world Affective Faces Database" (Li, Deng, Du, CVPR 2017). Internet photos labelled by many crowd workers. We use the 7-class "basic" subset: 15,339 images; we only evaluate on its **test** split of 3,068 images. |

## 6.2 FER2013 and FER+: what is inside
- Each image is **48×48 grayscale**: 2,304 numbers from 0 to 255.
- FER+ keeps the same images in the same order but adds, per image, the **vote counts** of 10 workers over: neutral, happiness, surprise, sadness, anger, disgust, fear, contempt, unknown, NF (not a face).
- The split names are inherited from FER2013: **Training**, **PublicTest** (we use as **validation**), **PrivateTest** (we use as the same-dataset **test**).

**How one label is made from votes.** Example: 7 votes happy, 2 neutral, 1 surprise. Happy has the most votes, so the label is **happy**. We also keep the vote shares `[neutral 0.2, happy 0.7, surprise 0.1]` as a "soft label" for optional use.

**What we kept and dropped** (`src/prep_ferplus.py`):
- Keep an image only if the **winning column is one of our 7 classes** and there is **no tie for first place**.
- Dropped 615 images whose winner was contempt, unknown or not-a-face, and 1,772 ties.
- Result: **33,500 of 35,887** images.

| Split | neutral | happy | surprise | sad | angry | disgust | fear | total |
|---|---|---|---|---|---|---|---|---|
| Training | 9,365 | 7,410 | 3,378 | 3,403 | 2,399 | **175** | 648 | 26,778 |
| PublicTest (validation) | 1,242 | 880 | 441 | 395 | 310 | **31** | 73 | 3,372 |
| PrivateTest (test) | 1,166 | 909 | 421 | 424 | 316 | **22** | 92 | 3,350 |

**Class imbalance.** Disgust and fear are rare. A model could score well by almost ignoring them, which is why we report **macro-F1** and **per-class recall** and not accuracy only. With 22 disgust test images, one image changes disgust recall by about 4.5 points, so disgust numbers are noisy.

**Majority baseline.** Always answering "neutral" scores **36.8%** on validation and **34.8%** on test. Every real model must beat this by a wide margin.

## 6.3 The duplicate problem
- 259 validation images (**7.7%**) and 274 test images (**8.2%**) are **exact pixel copies** of training images (always with the same label). 43 test images are also in validation. Training has 1,149 internal repeats.
- A model can "cheat" on these by memorising them.
- **Decision:** keep the standard splits (so we can compare with other papers), store a flag `dup_in_train`, and **report FER+ accuracy on the full set and on the de-duplicated set** (validation 3,113 images, test 3,076 images). This is rule 2 of `CLAUDE.md`.

## 6.4 RAF-DB: what is inside
- **100×100 colour (RGB)** face crops, already aligned (file names end in `_aligned.jpg`). The Kaggle copy has folders `DATASET/train/1..7` and `DATASET/test/1..7` plus label CSVs. Official split: **12,271 train / 3,068 test**.
- The folder numbers differ from our class order, so we map them:

| Our class (number) | 0 neutral | 1 happy | 2 surprise | 3 sad | 4 angry | 5 disgust | 6 fear |
|---|---|---|---|---|---|---|---|
| RAF-DB folder | 7 | 4 | 1 | 5 | 6 | 3 | 2 |
| RAF-DB test images | 680 | 1,185 | 329 | 478 | 162 | 160 | 74 |

- In code the mapping is `{1:2, 2:6, 3:5, 4:1, 5:3, 6:4, 7:0}` (RAF-DB folder number : our class number). It was verified by comparing class sizes and by looking at 8 random faces from each folder. A wrong mapping would silently ruin every cross-dataset result, which is why we checked by eye.
- **Caveats:** third-party Kaggle copy, not the official release; licence is **academic and non-commercial, no redistribution, cite the original paper**.

## 6.5 Why use two datasets? (dataset shift again)
FER+ faces are small grayscale crops from image search. RAF-DB faces are tighter crops, in colour, from higher-resolution photos, labelled in a different process. So RAF-DB is a realistic "new source". Testing there shows how well a model generalises to data it has never seen.

---

# 7. What we did to the images, with the mathematics

**Short answer: nothing was cropped and no part of any face was removed.** All images are square, so shapes never change.

For each operation below you get: what it is, why we used **this** method, the maths in simple steps with a tiny example, and how the computer does it.

**A note on how a computer does arithmetic.** A computer stores every number in binary (0s and 1s). It can add, subtract, multiply and divide very fast. More complicated things (like `cos`, `exp`, `log`) are built from these basic operations by hardware or by small repeating formulas. So whenever you see a formula below, remember: the computer just follows it step by step with +, −, ×, ÷ on numbers in the image grid. It does not "understand" a face; it processes numbers.

## 7.1 Converting RAF-DB colour to grayscale (`prep_rafdb.py`)
- **What:** FER+ has no colour, so we remove colour from RAF-DB to match.
- **Method:** `PIL.Image.convert("L")`, which uses the standard luma formula:

  **L = 0.299 × R + 0.587 × G + 0.114 × B**

- **Why this weighting?** Human eyes are most sensitive to green and least to blue, so green gets the biggest weight. The three weights add up to 1 (0.299 + 0.587 + 0.114 = 1), so a white pixel (255, 255, 255) stays 255.
- **Example:** a skin-tone pixel with R = 200, G = 150, B = 100:
  L = 0.299×200 + 0.587×150 + 0.114×100 = 59.8 + 88.05 + 11.4 = **159.25**, stored as 159.
- **Why not just average R, G, B?** A plain average treats the colours equally, which looks unnatural; the luma formula is the standard.

## 7.2 Shrinking RAF-DB from 100×100 to 48×48 (`prep_rafdb.py`)
- **What:** make RAF-DB the same size as FER+.
- **Method: area averaging (PIL `Image.BOX` filter).** Each output pixel is the **average of all the input pixels it covers**.
- **Why this method?** (1) The whole face stays in view (no cropping). (2) Averaging blurs a little, which gives RAF-DB a sharpness similar to FER+'s small, blurry images, so the only difference between the datasets is the faces and conditions, not the pixel format. (3) It does not create jagged edges (aliasing). If we had picked every n-th pixel (nearest-neighbour) we would throw most pixels away and get a jagged image.
- **Maths:** 100/48 ≈ 2.08, so each output pixel covers about a 2.08 × 2.08 block of input pixels. Simple version with a 2×2 block of values [10, 20, 30, 40]: the output is (10 + 20 + 30 + 40) / 4 = **25**. PIL's BOX filter gives every input pixel whose centre lies inside the output pixel's window the same weight (a window is about 2×2 pixels, sometimes 3 wide) and does not weight partly covered pixels. We checked this on all 2,304 output pixels of a real image: the hand calculation matches PIL to within 1 grey level (`python src/demo_steps.py --part 2`).
- **Why shrink first instead of feeding 100×100 to the network?** So that "resolution/sharpness" does not masquerade as dataset shift. If RAF-DB were sharper, a gap could come from resolution, not from the data.

## 7.3 Making the data into numbers the network likes (`data.py`, function `_finish`)
All three steps happen on the GPU just before the network.

### Step 1: Scale to 0–1
Divide every pixel by 255. Example: 204 / 255 = 0.8.
*Why:* networks train better when inputs are small numbers.

### Step 2: Resize 48×48 → 64×64 (bilinear interpolation)
- **Code:** `F.interpolate(x, size=(64,64), mode="bilinear", align_corners=False, antialias=True)`.
- **Why resize at all?** The networks reduce the image size with stride-2 steps (halving) several times. A 48×48 input would shrink to almost nothing in the later layers; 64×64 stays a healthy size (64 → 32 → 16 → 8 → 4 → 2). **Upscaling adds no new information**; it only gives the network a bigger grid.
- **Why bilinear?** It is smooth, cheap and standard. The alternative, nearest-neighbour, makes blocky images. Bicubic is smoother still but costlier and not needed here.
- **Maths (the idea):** to compute a new pixel at a position that lies between four old pixels, take a **weighted average of the four nearest pixels, weighted by how close each one is**.
  - 1-D example: old pixels have brightness 10 (at position 0) and 30 (at position 1). The new pixel is at position 0.25. It is 25% of the way from the first to the second, so value = 10 × 0.75 + 30 × 0.25 = **15**.
  - 2-D example (four neighbours): top-left 10, top-right 30, bottom-left 50, bottom-right 70, new pixel at 0.5 horizontally and 0.5 vertically. First blend horizontally: top row = 10×0.5 + 30×0.5 = 20; bottom row = 50×0.5 + 70×0.5 = 60. Then blend vertically: 20×0.5 + 60×0.5 = **40**. Doing the horizontal blend then the vertical blend is why it is called *bi*-linear.
  - For each of the 64×64 output positions, the computer finds the matching spot in the 48×48 grid (scale factor 48/64 = 0.75), reads the four neighbours and blends them. That is millions of simple multiplications and additions, done in parallel on the GPU.
- `antialias=True` only matters when shrinking, so it has no effect here (we only enlarge).

### Step 3: Normalise to −1…+1
- **Formula:** x′ = (x − 0.5) / 0.5. Example: x = 0.8 → (0.8 − 0.5)/0.5 = 0.6; x = 0 → −1; x = 1 → +1; x = 0.5 → 0.
- *Why:* inputs centred around 0 with a similar spread make training more stable and faster (the weights start from small values and expect inputs of that size).

### Step 4: Channels
ResNet-18 and MobileNetV2 were designed for 3 colour channels, so the single gray channel is **copied three times** (verified identical). Mini-Xception takes the single channel as it is.

## 7.4 Augmentation (training images only, on the GPU)
**Idea:** show the network slightly changed copies of each image so it learns the expression and not exact pixels. It reduces overfitting. Each change is chosen **randomly every time an image is drawn**. Validation and test images are **never** augmented.

Order in the code (`gpu_augment`): flip → rotate + shift → brightness → contrast → clip to [0, 1].

| Operation | Setting | Why |
|---|---|---|
| Horizontal flip | probability 0.5 | faces are roughly left-right symmetric |
| Rotation | random in ±10° | heads are not perfectly upright |
| Shift | random up to ±4 pixels in x and y | face position varies |
| Brightness | multiply by a random factor in [0.8, 1.2] | lighting varies |
| Contrast | stretch around the image's average by a factor in [0.8, 1.2] | cameras vary |

### Flip
Reverse the order of the columns. Row `[1 2 3 4]` becomes `[4 3 2 1]`. The computer just reads each row backwards. A random number below 0.5 decides whether this image is flipped.

### Rotation and shift (one "affine" step)
- **Maths:** a point (x, y) rotated by angle θ goes to (x·cosθ − y·sinθ, x·sinθ + y·cosθ), then shifted by (tx, ty). The code builds the 2×3 matrix `[[cosθ, −sinθ, tx], [sinθ, cosθ, ty]]`.
- **Example with θ = 10°:** cos 10° ≈ 0.985, sin 10° ≈ 0.174. The point (10, 0) moves to (10×0.985, 10×0.174) = **(9.85, 1.74)**.
- **How the computer does it:** for every *output* pixel it works out which *input* position it came from (using the matrix), then reads that spot with bilinear blending (same method as 7.3). Positions outside the image become black (padding zeros).
- A 4-pixel shift on a 48-pixel image is 4/24 = 0.167 in the grid's [−1, 1] coordinate system (the code divides by 24 for that reason).

### Brightness
Multiply every pixel by a factor. Pixel 100 × 1.2 = 120; × 0.8 = 80.

### Contrast
Pull pixels away from (or toward) the image's average brightness: **new = (x − mean) × factor + mean**. Example: mean 100, pixel 150, factor 1.2: (150 − 100) × 1.2 + 100 = **160**. Pixel 60: (60 − 100) × 1.2 + 100 = **52**. Bright pixels get brighter and dark ones darker, so the image has more contrast.
After brightness and contrast, values are clipped to [0, 1] (anything above 1 becomes 1, below 0 becomes 0).

### Why do augmentation on the GPU?
The first version, with CPU augmentation, took **17 seconds per epoch** just to load data, and extra worker processes made no difference on Windows. We store the whole dataset (about 100 MB) on the GPU and augment each batch there: **0.39 seconds per epoch**. The evaluation path is mathematically identical to the CPU reference (maximum difference 0.0000).

## 7.5 Summary of the image path

```
FER+ (48x48 gray)  ----------------------------------┐
RAF-DB (100x100 colour) -> gray (L formula)           │
                        -> area-average to 48x48 ------┤
                                                       ▼
        /255  ->  (training only: flip, rotate+shift, brightness, contrast)
        ->  bilinear resize to 64x64  ->  (x-0.5)/0.5  ->  copy to 3 channels (ResNet, MobileNet) or keep 1 (Mini-Xception)
```

---

# 8. How a model decides: the maths of a CNN

## 8.1 From image to answer

```
face image (64×64) ─► many convolution layers (features) ─► 7 numbers = logits
                                                              │ softmax
                                                              ▼
                                         7 probabilities adding to 1 ─► biggest = predicted emotion
```

1. **Features.** Early layers detect edges and blobs, deeper layers combine them into eyes, mouth corners, wrinkles, and finally expression patterns. Nobody writes these by hand; they are learned.
2. **Logits.** The last layer outputs one raw score per class.
3. **Softmax** turns scores into probabilities.
4. **Prediction** = the class with the largest probability. That largest probability is also the model's **confidence**.

## 8.2 Softmax
- **Formula:** p_k = exp(z_k) / (exp(z_1) + ... + exp(z_7)). `exp(z)` means e^z where e ≈ 2.718.
- **Why exp?** It makes every number positive and makes the biggest score stand out more.
- **Example:** logits z = [3, 1, 0]. exp(3) = 20.09, exp(1) = 2.72, exp(0) = 1. Sum = 23.81. Probabilities = [20.09/23.81, 2.72/23.81, 1/23.81] = **[0.844, 0.114, 0.042]**. They add to 1.
- **How the computer gets exp:** it uses a built-in routine that adds up a series (e^z = 1 + z + z²/2 + z³/6 + ...) to enough accuracy, or a hardware instruction. We never compute it by hand.

## 8.3 Cross-entropy loss (the training signal)
- **Formula:** L = −log(p_true), where p_true is the probability the model gave to the **correct** class.
- **Examples:** p_true = 0.9 → L = −ln 0.9 = **0.105** (small, good). p_true = 0.1 → L = **2.30** (large, bad). If the model is certain and right (p = 1), L = 0.
- Training changes the weights to push L down on average.
- **Hard label vs soft label.** A hard label is one-hot: "happy" = [0,1,0,0,0,0,0]. A soft label is a probability vector (human votes or a teacher's output). Soft labels say how *similar* classes look, which is the key idea behind distillation.

## 8.4 Convolution
- **What:** a small window (filter) of weights slides over the image. At each position, multiply the weights by the pixels under them and add everything up. That sum is one pixel of the output "feature map". One layer has N filters, giving N output maps (channels).
- **Tiny example (3×3 filter on a 3×3 patch):**

  patch = [[1, 2, 0], [0, 1, 3], [2, 0, 1]], filter = [[1, 0, −1], [1, 0, −1], [1, 0, −1]] (detects vertical edges).
  Multiply matching entries and add: (1×1 + 2×0 + 0×−1) + (0×1 + 1×0 + 3×−1) + (2×1 + 0×0 + 1×−1) = 1 + (−3) + 1 = **−1**.
  Slide one step right, repeat. That is the whole operation.
- **Parameters of one conv layer:** D × D × M × N (+ N biases) for kernel size D, M input channels, N filters.
- **Cost:** D × D × M × N multiply-adds for each output position, times the number of output positions.
- **Worked example (checked by our profiler):** input 3×64×64, 8 filters of 3×3 with "same" padding: weights = 8 × 3 × 9 = **216**; output positions = 64 × 64 = 4,096; FLOPs = 216 × 4,096 = **884,736** (the profiler returned exactly this).
- **Why convolution and not "connect everything"?** The same small filter is reused at every position, so there are far fewer weights, and a pattern (like an eye corner) is detected wherever it appears.

## 8.5 ReLU
- **Formula:** ReLU(x) = max(0, x). Negative numbers become 0; positive numbers stay. Example: [−2, 3, 0.5, −1] → [0, 3, 0.5, 0].
- *Why:* without it, a stack of layers collapses into a single linear function. ReLU adds the bending that lets a network represent complicated rules. (MobileNetV2 uses ReLU6 = min(max(0, x), 6).)

## 8.6 Batch normalisation (BN)
- **Idea:** re-centre and re-scale each channel's numbers (using the batch's average and spread), then apply a learned scale and shift. It makes training faster and more stable.
- **Formula:** x̂ = (x − μ) / √(σ² + ε), then y = γ·x̂ + β. μ = average, σ² = variance, ε = tiny number to avoid dividing by zero, γ and β = learned.
- **Example:** values [2, 4, 6]: μ = 4, σ² = ((−2)² + 0 + 2²)/3 = 2.67, σ = 1.63. x̂ = [−1.22, 0, +1.22].
- **At test time** it uses stored running averages, so BN becomes a fixed multiply-and-add. This means it can be **folded** into the previous convolution (merged into its weights). Folding is important for quantization (Section 13).

## 8.7 Pooling
- **Max-pooling:** keep the largest value in each small window. Window [[1,3],[2,8]] → **8**. It shrinks the map and keeps the strongest signal.
- **Global average pooling (GAP):** average each whole feature map into one number. Example: a map with values summing to 64 over 16 positions → 4. It has **zero parameters** and replaces the huge fully connected layers that hold about 90% of the parameters in networks like VGG-16.

## 8.8 Residual (skip) connection
- **Formula:** output = F(x) + x. The block learns a *correction* F to its input and the input is added back.
- *Why:* gradients flow through the skip path, which makes very deep networks trainable (ResNet; also used in Mini-Xception).

## 8.9 Depthwise-separable convolution (MobileNetV2, Mini-Xception)
Splits one expensive convolution into two cheap ones:
1. **Depthwise:** one D×D filter **per input channel** (looks in space only).
2. **Pointwise:** a 1×1 convolution across channels (mixes channels only).

- **Cost ratio** vs a standard convolution: (D²·M + M·N) / (D²·M·N) = 1/N + 1/D².
- **Example** D=3, M=N=64: standard = 3×3×64×64 = 36,864 weights; separable = 576 + 4,096 = 4,672 → about **8 times fewer** (0.127 = 1/64 + 1/9).
- **Why this matters later:** depthwise layers can have channels with very different weight sizes, which is what breaks per-tensor INT8 on MobileNetV2.

## 8.10 Fully connected layer
Every input connects to every output: A × B weights. Expensive, so modern small networks avoid it (hence GAP).

## 8.11 Parameters vs FLOPs vs latency (again)
Parameters = memory. FLOPs = arithmetic. Latency = real time, which also depends on memory movement and the quality of the software for that operation. We measure all three.

---

# 9. The three models

## 9.1 Why these three?
A range of sizes: **big (ResNet-18), medium (MobileNetV2), tiny (Mini-Xception)**. ResNet-18 carries the pruning story (plain convolutions are easy to prune). MobileNetV2 and Mini-Xception carry the distillation and depthwise-quantization story.

## 9.2 Mini-Xception: the tiny one (Paper 2: Arriaga et al., 2017)
- Designed for real-time emotion and gender recognition on a robot. About **60,000 parameters** (855 KB), about 66% on original FER2013.
- Ideas: no fully connected layers; **global average pooling**; **residual modules**; **depthwise-separable convolutions**.
- **Structure as implemented:** stem (two 3×3 convolutions with 8 filters, BN, ReLU) → four residual modules with 16, 32, 64, 128 filters (each: two separable convolutions, max-pooling, and a strided 1×1 convolution on the shortcut) → final convolution with 7 filters → GAP → logits. *The layer-by-layer match with Figure 3 of the paper was not checked (figures could not be read); the parameter count matches closely, which shows the size is right.*
- **Our numbers:** **56,951 learned parameters** (58,423 if BN running statistics are counted); 10.8 million FLOPs; 0.23 MB ONNX file; 0.31 ms CPU latency. Trained from scratch (random start), 1 input channel.
- **Role:** tiny student for distillation; quantization test; reference point. Since it is already tiny, pruning and INT8 give little.

## 9.3 ResNet-18: the big one (teacher, and the model we prune)
- 18 layers of plain convolutions arranged in residual **BasicBlocks**: conv1 → BN → ReLU → conv2 → BN, plus the shortcut added to the output. 8 blocks in 4 stages (`layer1` to `layer4`, two blocks each).
- With a 7-class head: **11,180,103 parameters**; **148.5 million FLOPs** at 64×64; ONNX **44.7 MB**; **4.14 ms** CPU latency (idle machine).
- **Trained baseline:** validation 84.5 ± 0.3%, FER+ test 83.0% (81.7% de-duplicated), RAF-DB 67.2%.
- Initialised from **ImageNet weights** (transfer learning), then fine-tuned.
- **Why prune it?** Plain convolutions are easy to prune. Rule from Paper 3: prune the **first** convolution of each block; the second convolution and shortcut must keep matching channels for the addition.

## 9.4 MobileNetV2: the medium one (student)
- Built from depthwise-separable convolutions in "inverted residual" blocks. **2,232,839 parameters**, **25.6 M FLOPs**, ONNX **8.9 MB**, **0.64 ms** CPU latency.
- **Trained baseline:** validation 83.3 ± 0.1%, FER+ test 82.0% (81.2% de-duplicated), RAF-DB 64.5%.
- ImageNet-pretrained, fine-tuned. Depthwise layers are known to be hard to quantize (Paper 4), so we expected it to be fragile in INT8, and it was.

## 9.5 Which input does each model get?
| Model | Input channels | Starting weights |
|---|---|---|
| ResNet-18 | 3 (gray copied three times) | ImageNet |
| MobileNetV2 | 3 | ImageNet |
| Mini-Xception | 1 | random |

---

# 10. How training works, with the mathematics

## 10.1 The training loop
For each epoch:
1. Shuffle the training set.
2. For each batch of 128 images: **forward pass** (images → logits) → **loss** → **backward pass** (compute gradients: how each weight should change) → **optimiser step** (change the weights).
3. After each epoch, measure accuracy on the **validation** set; save the checkpoint if it is the best so far (`best.pt`).
4. **Early stopping:** stop if validation accuracy has not improved for 8 epochs (maximum 40 epochs).
At the end, reload the best checkpoint, evaluate on all splits and save everything (Section 19).

## 10.2 Backpropagation and gradients (simple explanation)
- The **gradient** of the loss with respect to a weight tells you: "if I increase this weight a little, does the loss go up or down, and by how much?"
- Example: if making a weight bigger by 0.01 increases the loss by 0.002, the gradient is about 0.2; so we should decrease the weight.
- PyTorch computes all gradients automatically by applying the chain rule backwards through the network.

## 10.3 AdamW optimiser
- **Simple gradient descent:** new weight = old weight − learning rate × gradient.
- **Adam** improves this: it keeps a running average of the gradient, m (a smooth direction), and of its square, v (how noisy it is), and moves each weight by η · m̂ / (√v̂ + ε). Weights with noisy gradients take smaller steps (β1 = 0.9, β2 = 0.999).
- **AdamW** applies **weight decay** (shrinking weights slightly each step, here 1e-4) separately from the gradient step. This regularises the model properly.
- **Example of a single step:** gradient = 0.2, learning rate = 0.001, ignoring the averaging: change = −0.001 × 0.2 = −0.0002.

## 10.4 Learning rate and the cosine schedule
- **Base learning rates:** 1e-3 for Mini-Xception (from scratch), 3e-4 for the pretrained models.
- **Cosine schedule:** η_t = η_min + ½ (η_max − η_min) (1 + cos(π · t/T)): starts at η_max, decays smoothly to near zero.
- **Example:** η_max = 1e-3, η_min = 0. At t = 0: ½ × 1e-3 × (1 + 1) = 1e-3. At t = T/2: cos(π/2) = 0 → ½ × 1e-3 × 1 = **5e-4**. At t = T: cos π = −1 → 0.
- *Why:* big steps at the start to move fast, tiny steps at the end to settle precisely.

## 10.5 Early stopping and checkpoints
Training longer is not always better (overfitting). We keep the checkpoint with the best **validation** accuracy, so the choice never touches a test set.

## 10.6 The golden rule
**All choices** (epochs, hyper-parameters, the teacher, T and α, the pruning rule) use **FER+ validation only**. Test sets are only used to report. (Paper 3 reported the best *test* accuracy seen during retraining, which is optimistic; we do not.)

## 10.7 Seeds and noise
Seeds 0, 1, 2. We report mean ± standard deviation. A difference counts as real only if it is clearly bigger than the seed-to-seed noise, or if a bootstrap 95% confidence interval excludes zero (Section 15.6).

## 10.8 Batch size and memory
Batch 128 (drops to 64 if the 4 GB GPU runs out of memory). Each run stores: `config.json`, best checkpoint, raw logits for every split, labels, duplicate masks, `metrics.json`, `history.json`.

## 10.9 The overfit-128 test (why it matters)
Before trusting the training code, we train on just 128 images. A correct pipeline should reach about 100% accuracy on them. If it cannot, there is a bug (in data, loss or optimiser). It passed.

---

# 11. Compression tool 1: knowledge distillation (Paper 1: Hinton, Vinyals, Dean, 2015)

## 11.1 The idea in plain words
A hard label says only "this face is sad". A big, accurate **teacher** model says "70% sad, 20% neutral, 10% fear". That extra information ("this sad face also looks a bit neutral and a bit fearful") is called **dark knowledge**. A small **student** trained to copy the teacher's soft answers (as well as the true label) usually ends up better than the same student trained on hard labels alone.

## 11.2 Temperature softmax
- **Formula:** p_k(T) = exp(z_k / T) / Σ_j exp(z_j / T). A higher temperature T makes the distribution softer (less peaked).
- **Example**, logits z = [3, 1, 0]:
  - T = 1: exp(3), exp(1), exp(0) = 20.09, 2.72, 1 → **[0.844, 0.114, 0.042]**.
  - T = 4: z/T = [0.75, 0.25, 0] → exp = 2.117, 1.284, 1 (sum 4.401) → **[0.481, 0.292, 0.227]**.
  - So at T = 4 the small classes carry visible probability, which is exactly the extra information the student can learn.

## 11.3 The loss we use
**L = α · T² · KL( softmax(z_teacher / T) ‖ softmax(z_student / T) ) + (1 − α) · CE(z_student, y)**

- **First term:** make the student's softened answer match the teacher's.
- **Second term:** be right on the true label (cross-entropy).
- **α (alpha):** how much weight goes to the teacher term (0.3 = mostly true labels, 0.7 = mostly teacher).
- **T² factor:** the soft term's gradients shrink by 1/T² when T grows, so multiplying by T² keeps its influence the same size whatever T is.
- **KL divergence** measures how different two probability lists are. Formula: KL(p‖q) = Σ p·ln(p/q). **Example:** p = [0.7, 0.2, 0.1], q = [0.5, 0.3, 0.2]: 0.7·ln(1.4) + 0.2·ln(0.667) + 0.1·ln(0.5) = 0.2355 − 0.0811 − 0.0693 = **0.085**. It is 0 when p and q are identical.
- The teacher is **frozen**: `eval()` mode, no gradients. At deployment the student runs with T = 1 (normal softmax).

## 11.4 How we built it (`kd_loss` in `src/train.py`)
- The teacher (`resnet18_base_s2`) runs on the **same augmented batch** as the student inside the training loop. Mini-Xception takes 1 channel, so the gray channel is repeated 3 times for the teacher, exactly as in the data pipeline.
- **Five unit tests** (`python src/train.py --kdtest`):
  1. α = 0 gives exactly plain cross-entropy.
  2. If the student equals the teacher, the soft loss is zero.
  3. The soft-loss gradient has a similar size for T = 1 and T = 4 (the T² factor works).
  4. The teacher is frozen and receives no gradient.
  5. The teacher reproduces its saved validation accuracy (0.8476) through this exact code path.

## 11.5 The grid and the choice
- **Grid:** 2 students (MobileNetV2, Mini-Xception) × T ∈ {1, 2, 4, 8} × α ∈ {0.3, 0.5, 0.7} = 24 runs, seed 0.
- **Selection:** by **validation accuracy only**: MobileNetV2 **T = 4, α = 0.7**; Mini-Xception **T = 2, α = 0.3**.
- The grid was **flat** (about 0.8 points of validation spread across 12 settings with one seed, so partly noise). So we confirmed with **3-seed finals** before drawing conclusions.
- **Related literature (Paper 6)**: Lee et al. use a teacher weight λ = 0.3, which sits inside our α grid, so no extra run was needed.

---

# 12. Compression tool 2: structured filter pruning (Paper 3: Li et al., 2017)

## 12.1 The idea in plain words
Some filters in a network contribute very little. If we remove a **whole filter** (not single weights), the layer really becomes smaller and faster, with no special software. The next layer loses the matching input channel too.

## 12.2 Scoring filters with the ℓ1 norm
- **Formula:** s_j = Σ |weights of filter j|, the sum of absolute values.
- **Example:** filter weights [0.5, −0.3, 0.2, −0.1] → 0.5 + 0.3 + 0.2 + 0.1 = **1.1**. Another filter [0.05, −0.02, 0.01, 0.0] → **0.08**. The second filter is weak and is removed first.
- **Why ℓ1?** It is the method of Paper 3 and very simple: a filter with small weights produces small outputs, so removing it changes the layer least.
- **How the computer does it:** take the absolute value of each weight (drop the minus sign) and add them up, once per filter, then sort the scores.

## 12.3 The procedure
1. Score every filter in the layer.
2. Remove the lowest-scoring fraction (30, 50 or 70%).
3. **Build new smaller layers** and copy the surviving weights into them.
4. **Fine-tune** briefly with a low learning rate so the network recovers.

## 12.4 Savings
Removing m of the n filters of a layer also removes m input channels of the next layer, so about m/n of the cost of **both** layers disappears. In a ResNet block, pruning 50% of `conv1` halves `conv1` and the input side of `conv2`.

## 12.5 How we built it (`src/prune.py`)
- ResNet-18 has 8 residual blocks. In each we prune only the **first** convolution (and its BN channels) and remove the matching input channels of the **second** convolution. The block's output and the shortcut stay untouched, so the addition still works. (That is why we do not prune the second convolution.)
- **Sensitivity analysis first (Day 5):** prune one block at a time from 10% to 90% with no retraining and watch validation accuracy.
  - `layer2.0` is by far the most fragile (about 6.9 points lost already at 30%).
  - `layer3.1` and `layer4.0` tolerate heavy pruning.
  - ℓ1 ranking beat random filters by about 1.4 points on average.
  - The fragile blocks are the first block of the second and third stages, where the number of feature maps changes (Li et al. found the same).
- **Two rules:** *Uniform* (same % in every block: 30/50/70). *Skip* (50% everywhere except `layer2.0` and `layer3.0`, which stay whole). Skip costs a bit more size (6.24 M instead of 5.69 M parameters) but was better on validation.
- **Exactness check:** in double precision on the CPU, the pruned network gives the same output as the original network with the removed filters set to zero (difference 5e-15). So pruning removes exactly what we intend.
- **Two fine-tuning styles:** CE (plain labels) and KD (distillation from the **unpruned** teacher, T = 4, α = 0.5, not tuned). Up to 15 epochs, learning rate 1e-4.
- **Two controls at 50%:** *random filters* instead of ℓ1; and the same small architecture *trained from a random start* ("scratch", up to 40 epochs).

---

# 13. Compression tool 3: INT8 quantization (Paper 4: Jacob et al., 2018)

## 13.1 The idea in plain words
Normally every weight is stored as a **32-bit float** (a decimal number with high precision). Quantization replaces it with an **8-bit integer** (a whole number from −128 to 127, or 0 to 255). That is **4 times less memory**, and CPUs can do integer arithmetic faster with special instructions (our CPU has AVX-512 VNNI).

## 13.2 How the computer stores numbers (basic)
- A **float32** uses 32 bits (32 binary digits) and can hold numbers like 0.4137. A **uint8** uses 8 bits and holds only 256 different whole numbers (0 to 255). An **int8** holds −128 to 127.
- Quantization maps a continuous range of real values onto those 256 steps. Information is lost by **rounding**; the art is to keep the loss small.

## 13.3 The affine mapping
- **Formula:** real value r = S × (q − Z), where q is the stored integer, **S** is the **scale** (size of one step) and **Z** is the **zero-point** (the integer that represents real 0).
- **Worked example:** range [−1, 2] → 3 units across 255 steps → S = 3/255 = 1/85, Z = 85. Real 0.4 → q = round(0.4 / S) + Z = round(34) + 85 = **119**. Back: (119 − 85)/85 = 0.4. Real 0 maps exactly to 85, so zero padding stays exact.
- **Rounding error example:** real 0.405 → 0.405 × 85 = 34.43 → rounds to 34 → comes back as 0.4. The error is 0.005, at most half a step (S/2 = 0.0059).

## 13.4 Integer arithmetic (idea)
Multiplication of quantized values is done with integers and an int32 accumulator (so sums do not overflow), and a rescale at the end. The bias is stored as int32. **Batch normalisation is folded into the preceding convolution first** so there is nothing left to quantize separately.

## 13.5 Per-tensor vs per-channel scales (the heart of our MobileNetV2 finding)
- **Per-tensor:** one scale for the whole weight tensor of a layer.
- **Per-channel:** one scale for each output channel.
- **Why it matters (simplified example, symmetric 8-bit with 127 steps):** a layer has two channels. Channel A weights up to 10; channel B weights up to 0.1.
  - Per-tensor: scale = 10/127 = 0.0787. Channel B's weight 0.05 → 0.05/0.0787 = 0.64 → rounds to **1** → comes back as 0.0787 (57% error). Weight 0.03 → 0.38 → rounds to **0** → the weight vanishes.
  - Per-channel: channel B gets its own scale 0.1/127 = 0.00079, so 0.05 → 63 → comes back as 0.0496 (tiny error).
- **In MobileNetV2:** 8 of 17 depthwise layers have channel ranges differing by more than **100×** (up to **1,640×**). One shared scale rounds the small channels to zero. This is exactly the failure Paper 4 predicted.

## 13.6 Post-training quantization (PTQ) and calibration
- **PTQ:** quantize a finished model; no retraining.
- **Calibration:** to choose activation ranges we run **300 training images** (random choice, un-augmented, seeded) through the model and record the smallest and largest value at each layer (**MinMax** method). **Never test images.**
- **QAT (quantization-aware training):** simulating rounding during training. Not used in the main study (only PTQ), although Extra 7 uses a form of it for weights.

## 13.7 How we built it (`src/quantize.py`)
1. Export the trained FP32 model to ONNX (batch size 1). Check ONNX Runtime reproduces PyTorch (at least 99.94% of predictions agree, accuracy within 0.03 points). From then on INT8 is compared with this FP32 ONNX model, so the comparison is fair.
2. `quant_pre_process`, then ONNX Runtime **static quantization** (QDQ format): weights → int8, activations → uint8, ranges from MinMax calibration on 300 training images.
3. Evaluate the INT8 model on the three splits **one image at a time** and save its logits like any run.
4. Do it **twice**: per-channel and per-tensor scales.
5. **Diagnosis (`weight_range.py`):** for every convolution compute the largest absolute weight of each output channel (after BN folding) and the ratio largest ÷ smallest.
6. **Calibration checks on MobileNetV2:** five random subsets, 100/300/500 images, MinMax/percentile/entropy: all changed FER+ accuracy by at most about 0.2 points, so calibration settings are not the cause.

## 13.8 Why Mini-Xception gets slower in INT8
At 10.8 M FLOPs the model is so small that the extra "quantize" and "dequantize" steps cost more time than the integer arithmetic saves. INT8 only shrinks its file (0.23 → 0.12 MB).

---

# 14. Combined pipelines

Stages applied in order, each reported separately so you can see where size, speed and accuracy change.

| Pipeline | Stages |
|---|---|
| **A** | ResNet-18 → prune 50% (skip rule) → KD fine-tune → INT8 per-channel |
| **A′** | same with the uniform rule |
| **B** | MobileNetV2 trained with distillation from ResNet-18 → INT8 per-channel |
| **C** | Mini-Xception trained with distillation from ResNet-18 → INT8 per-channel |
| **Order check** | Is it better to prune a trained model and fine-tune it, or to train the small architecture from scratch with distillation and then quantize? Both orders measured. |

No new training was needed: each pipeline uses runs that already existed (seeds 0 to 2) and their INT8 versions.

---

# 15. How we measure everything (metrics and statistics)

## 15.1 Accuracy
Correct predictions ÷ total. Example: 83 correct out of 100 = 83%. Headline number, but it hides rare classes.

## 15.2 Precision, recall, F1, macro-F1
For one class (say "fear"):
- **Recall** = of all true fear images, how many did we find? (found ÷ all real fear).
- **Precision** = of all images we called fear, how many really were fear?
- **F1** = 2 × precision × recall ÷ (precision + recall). Example: precision 0.8, recall 0.5 → 2×0.8×0.5/1.3 = **0.615**.
- **Macro-F1** = average of the per-class F1 values with every class counting equally. It is fair under class imbalance (disgust counts as much as neutral).
- **Per-class recall** shows *which emotions break first*.

## 15.3 Confusion matrix
A 7×7 table: rows = true class, columns = predicted class. The diagonal is correct answers; off-diagonal cells show which emotions get mixed up (for example disgust → angry).

## 15.4 ECE: expected calibration error ("is the model's confidence honest?")
- Group predictions into **15 confidence bins**. In each bin compare average confidence with real accuracy. **ECE = Σ_bins (n_bin / N) · |accuracy_bin − confidence_bin|.**
- **Example:** a bin holding 30% of samples where confidence is 0.90 but only 70% are correct adds 0.3 × 0.2 = **0.06**.
- Our sanity tests: a perfect, confident model → 0.000; random guesses at 99% confidence → 0.842; a model that says 70% and is right 70% → 0.001.
- **Over-confidence** (confidence higher than accuracy) is common and bigger under dataset shift.

## 15.5 Parameters, file size, FLOPs, latency
- **Parameters / MB:** counted from the model / the ONNX file.
- **FLOPs:** counted by fvcore (1 multiply-add = 1 FLOP, as in Paper 3).
- **CPU latency (ms):** ONNX Runtime, batch 1, **1 thread**, 50 warm-up runs then 500 timed runs; repeated 3 times; we report the median (and the 95th percentile). **Median** = middle value when sorted, so a few slow outliers do not distort it. All final latencies come from `src/latency_idle.py`, run on an idle, plugged-in machine with nothing else running (earlier numbers taken at the end of training runs were provisional).

## 15.6 Statistics: is a difference real?
- **Seed spread:** mean ± standard deviation over seeds 0, 1, 2.
- **Paired bootstrap for the change in the shift gap:** take the test images; draw **1,000** random resamples **with replacement** (FER+ and RAF-DB resampled separately; each model averaged over its three seeds); recompute the change each time; read off the 2.5% and 97.5% percentiles = a **95% confidence interval**.
  - *Simple picture:* imagine putting every test image on a slip of paper in a bag. Draw a slip, note it, put it back, repeat until you have as many as the original test set. That is one resample; some images appear twice, some not at all. Repeat 1,000 times and see how much the answer wobbles.
  - *"Paired"* means both models are scored on the same resampled images, so image difficulty cancels.
- **Our rule:** a change is **real** if the 95% interval excludes zero. We also note when it exceeds two seed standard deviations.
- **Why not more seeds?** Time. Differences below about half a point should not be over-read.

## 15.7 Temperature scaling (`src/calibration.py`)
- A model is over-confident if its probabilities exceed its real hit rate. **Temperature scaling** divides all logits by one number T before softmax. T > 1 makes the output less confident. **It never changes the predicted class**, so accuracy is unchanged; only confidence (and ECE) changes.
- **Example:** logits [4, 1, 0]. T = 1 → p(top) = 54.6 / (54.6 + 2.72 + 1) = **0.936**. T = 2 → logits [2, 0.5, 0] → 7.39 / (7.39 + 1.65 + 1) = **0.736**. Same winner, less confident.
- We fit T on the FER+ **validation** set by minimising cross-entropy, then check ECE on FER+ and RAF-DB. **Reliability diagrams** plot real accuracy against confidence per bin; a perfect model lies on the diagonal.

## 15.8 Decision margin (`src/margin_analysis.py`)
The margin of a prediction is the **top logit minus the second-highest logit**. A small margin means the model almost changed its mind, so a tiny disturbance (like INT8 rounding) can flip the answer. A "**flip**" = the INT8 model answers differently from the FP32 model on the same image.

## 15.9 Full set vs de-duplicated set
Every FER+ metric is reported both ways (Section 6.3).

## 15.10 What is saved for every run
Raw **logits** for val, FER+ test and RAF-DB test, plus labels and duplicate masks. Any new metric can be computed later without re-running the model.

---

# 16. The results

All numbers are means over 3 seeds unless stated. "Gap" = shift gap = FER+ test accuracy minus RAF-DB accuracy (points). Brackets show the de-duplicated FER+ test accuracy.

## 16.1 Baselines

| Model | Params | FLOPs | CPU latency | FER+ test | RAF-DB | Gap | ECE FER+ / RAF-DB |
|---|---|---|---|---|---|---|---|
| ResNet-18 | 11.2 M | 148 M | 4.14 ms | 83.0% (81.7%) | 67.2% | 15.8 | 0.106 / 0.250 |
| MobileNetV2 | 2.2 M | 25.6 M | 0.64 ms | 82.0% (81.2%) | 64.5% | 17.6 | 0.082 / 0.241 |
| Mini-Xception | 57 K | 10.8 M | 0.31 ms | 78.5% (77.8%) | 66.3% | 12.2 | 0.035 / 0.152 |

- Seeds agree within about 1 point.
- **Every model loses 12 to 18 points on the unseen dataset.** Dataset shift is large and real.
- The smallest model has the smallest gap and best calibration (partly because it is lower on FER+, so it has less to lose).
- **All three fail the same way on RAF-DB:** recall for surprise ≈ 0.2, disgust ≈ 0.02, fear ≈ 0.1, while neutral and happy stay near 0.9. We checked the confusion matrices to be sure this is not a label-mapping bug (neutral and happy are right, so the mapping is fine): it is genuine dataset shift.

## 16.2 Distillation

| | FER+ test | RAF-DB | Gap | ECE FER+ |
|---|---|---|---|---|
| MobileNetV2 baseline → KD | 82.0% → 83.2% | 64.5% → 67.0% | 17.6 → 16.2 | 0.082 → 0.101 |
| Mini-Xception baseline → KD | 78.5% → 79.6% | 66.3% → 66.8% | 12.2 → 12.8 | 0.035 → 0.068 |

- About **+1 point on FER+** for both students.
- **MobileNetV2:** also +2.6 points on RAF-DB; gap change −1.43 (95% interval [−2.42, −0.44]: real). Its *sad* recall on RAF-DB rises from 0.42 to 0.52.
- **Mini-Xception:** gap change +0.56 (interval [−0.40, +1.51]): not distinguishable from zero.
- KD does **not** rescue surprise, disgust or fear (the teacher fails on them too) and makes calibration a little **worse**.

## 16.3 Pruning (ResNet-18, after fine-tuning)

| Config | Params | FLOPs | Latency | FER+ test | RAF-DB | Gap |
|---|---|---|---|---|---|---|
| unpruned | 11.18 M | 148 M | 4.14 ms | 83.0% | 67.2% | 15.8 |
| 30%, KD | 7.88 M | 108 M | 3.29 ms | 83.7% | 67.1% | 16.6 |
| 50%, KD | 5.69 M | 80 M | 1.81 ms | 83.3% | 67.2% | 16.2 |
| 50% skip, KD | 6.24 M | 94 M | 2.19 ms | 83.8% | 67.4% | 16.4 |
| 70%, KD | 3.49 M | 52 M | 1.45 ms | 81.2% | 65.8% | 15.4 |
| 50% random filters, KD (control) | 5.69 M | 80 M | 1.80 ms | 82.4% | 66.5% | 15.9 |
| 50% architecture from scratch, KD (control) | 5.69 M | 80 M | 1.83 ms | 83.3% | **68.8%** | **14.5** |

- **50% pruning is almost free** (80 M of 148 M FLOPs left; latency 4.14 → 1.81 ms; no measurable loss). **70%** costs about 2 points on both datasets.
- **KD fine-tuning beats plain-label fine-tuning** in all four paired comparisons (0.7 to 0.9 points on FER+).
- **None of the eight pruned configurations changes the gap beyond noise** (every interval includes zero).
- **Random filters** are about 1 point worse on FER+ than ℓ1 filters, so ℓ1 ranking helps a little.
- **Surprise:** the same small architecture trained from a random start matched the pruned-and-fine-tuned model on FER+ and was *better* on RAF-DB (68.8% vs 67.2%). Li et al. found the opposite. See Extra 1.

## 16.4 INT8 quantization

| Model | Size | Latency | FER+ test | RAF-DB | Gap | ECE RAF-DB |
|---|---|---|---|---|---|---|
| ResNet-18 | 44.7 MB | 4.14 ms | 83.0% | 67.2% | 15.8 | 0.250 |
| ResNet-18 → INT8 per-channel | 11.3 MB | 0.87 ms | 83.1% | 67.1% | 15.9 | 0.251 |
| MobileNetV2 | 8.9 MB | 0.64 ms | 82.0% | 64.5% | 17.6 | 0.241 |
| MobileNetV2 → INT8 per-channel | 2.6 MB | 0.39 ms | 81.9% | 63.1% | 18.8 | 0.256 |
| MobileNetV2 → INT8 per-tensor | 2.4 MB | 0.36 ms | **80.1%** | **60.9%** | 19.2 | 0.278 |
| Mini-Xception | 0.23 MB | 0.31 ms | 78.5% | 66.3% | 12.2 | 0.152 |
| Mini-Xception → INT8 per-channel | 0.12 MB | **0.62 ms** | 78.9% | 66.2% | 12.7 | 0.153 |

- **ResNet-18 (and every pruned ResNet-18) is unaffected by INT8** (within about 0.2 points) and about 5× faster.
- **MobileNetV2 is fragile.** Per-channel: −0.15 on FER+, −1.34 on RAF-DB (gap +1.19, interval [+0.65, +1.74]). Per-tensor: −1.98 on FER+, **−3.60 on RAF-DB** (gap +1.62, interval [+0.75, +2.55]); most of the loss is in sad, angry and happy recall.
- **Why:** 8 of 17 depthwise layers have channel weight ranges differing by more than 100× (up to 1,640×). Mini-Xception's depthwise layers differ by at most 3× and show no per-tensor penalty. This matches Paper 4.
- **Mini-Xception is slower in INT8** (0.31 → 0.62 ms).

## 16.5 Combined pipelines

| Stage | Size | Latency | FER+ test | RAF-DB | Gap |
|---|---|---|---|---|---|
| A: ResNet-18 baseline | 44.7 MB | 4.14 ms | 83.0% | 67.2% | 15.8 |
| A: + prune 50% (skip) + KD | 24.9 MB | 2.19 ms | 83.8% | 67.4% | 16.4 |
| A: + INT8 | **6.3 MB** | **0.61 ms** | 83.7% | 67.4% | 16.3 |
| Order check: 50% architecture from scratch, KD | 22.7 MB | 1.83 ms | 83.3% | 68.8% | 14.5 |
| Order check: + INT8 | 5.8 MB | 0.55 ms | 83.3% | **69.0%** | 14.3 |
| B: MobileNetV2 + KD → INT8 per-channel | 2.6 MB | 0.38 ms | 82.9% | 66.3% | 16.6 |
| C: Mini-Xception + KD → INT8 per-channel | 0.12 MB | 0.62 ms | 79.4% | 66.5% | 12.9 |

**Pipeline A is the headline result:** about 7× smaller and about 7× faster with accuracy unchanged on both datasets.

## 16.6 The shift gap with confidence intervals
- Pruning does not change the gap for ResNet-18 (all eight intervals include zero).
- Per-channel INT8 does not change it for ResNet-18; widens it slightly for Mini-Xception (+0.46) and by +1.19 for MobileNetV2.
- Per-tensor INT8 widens MobileNetV2's gap (+1.62).
- Distillation narrows MobileNetV2's gap (−1.43).
- **Why compression mostly leaves the gap alone:** the gap comes from what the model has seen (rare classes, different faces and cameras). Compression changes weights a little but not the data, so it removes accuracy about equally on both datasets and the *difference* stays put.

## 16.7 Which emotions break first (RAF-DB recall)

| Model | neutral | happy | surprise | sad | angry | disgust | fear |
|---|---|---|---|---|---|---|---|
| ResNet-18 | 0.87 | 0.89 | 0.21 | 0.50 | 0.59 | 0.02 | 0.13 |
| prune 50% skip, KD → INT8 | 0.88 | 0.89 | 0.18 | 0.53 | 0.59 | 0.02 | 0.11 |
| prune 70%, KD | 0.84 | 0.88 | 0.18 | 0.53 | 0.50 | 0.02 | 0.08 |
| MobileNetV2 | 0.89 | 0.86 | 0.17 | 0.42 | 0.54 | 0.02 | 0.09 |
| MobileNetV2 → INT8 per-tensor | 0.93 | 0.79 | 0.18 | 0.33 | 0.47 | 0.01 | 0.09 |
| Mini-Xception | 0.87 | 0.86 | 0.16 | 0.56 | 0.58 | 0.01 | 0.10 |

- Surprise, disgust and fear are near the floor **before** compression and stay there.
- Classes that break **because of** compression are borderline ones: at 70% pruning angry and fear fall most; with per-tensor INT8, MobileNetV2 loses sad, angry and happy and sends more sad faces to "neutral".
- Most common mix-ups everywhere: disgust → angry, fear → surprise, sad → neutral.

## 16.8 Calibration

| Model | Fitted T | ECE FER+ before → after | ECE RAF-DB before → after |
|---|---|---|---|
| ResNet-18 | 2.15 | 0.106 → 0.016 | 0.250 → 0.151 |
| MobileNetV2 | 1.73 | 0.082 → 0.018 | 0.241 → 0.157 |
| MobileNetV2 → INT8 per-tensor | 1.85 | 0.096 → 0.019 | 0.278 → 0.174 |
| Mini-Xception | 1.10 | 0.035 → 0.021 | 0.152 → 0.133 |

- Models are **over-confident on RAF-DB** (ECE 0.15 to 0.26 against 0.03 to 0.12 on FER+).
- One temperature fitted on FER+ fixes almost all the FER+ over-confidence but only part of the RAF-DB one. Calibration under shift cannot be repaired with source data alone.
- Compression barely changes calibration (except per-tensor MobileNetV2, which worsens it); distillation makes it a bit worse.

## 16.9 The recipe (what to use for which need)

| If you need | Use | FER+ | RAF-DB | Size | Latency |
|---|---|---|---|---|---|
| Highest FER+ accuracy at low cost | prune 50% skip, KD → INT8 per-channel | 83.7% | 67.4% | 6.3 MB | 0.61 ms |
| Best accuracy on the unseen dataset | 50% architecture from scratch, KD → INT8 | 83.3% | 69.0% | 5.8 MB | 0.55 ms |
| Fastest accurate model | MobileNetV2 + KD → INT8 **per-channel** | 82.9% | 66.3% | 2.6 MB | 0.38 ms |
| Smallest file | Mini-Xception + KD → INT8 per-channel | 79.4% | 66.5% | 0.12 MB | 0.62 ms |
| Fastest of all on this CPU | Mini-Xception + KD (FP32) | 79.6% | 66.8% | 0.23 MB | 0.32 ms |

**Rules:** never use per-tensor scales for MobileNetV2 (unless using the Extra 7 recipe); do not quantize the tiniest model if speed is the goal; if the target data differ from the training data, **test on that data before deploying**, because neither accuracy nor confidence transfers.

---

# 17. The seven extra experiments (after the freeze)

The main results were frozen on Day 10. Because the project was ahead of schedule, we ran seven more experiments, each answering a doubt left open in the report. They use separate run names and change none of the main tables.

## Extra 1: Schedule-matched scratch control
- **Doubt:** the "scratch" model trained up to 40 epochs while fine-tuned models got 15. Maybe it won only because it trained longer.
- **What we did:** trained the 50% uniform architecture from a random start and from pruned weights, **both at 15 and 40 epochs** (KD, 3 seeds; `run_extra_scratch.ps1`).

| 50% uniform architecture, KD | FER+ | RAF-DB | Gap |
|---|---|---|---|
| random start, 15 epochs | 81.1% | 67.9% | 13.2 |
| pruned weights, 15 epochs | 83.3% | 67.2% | 16.2 |
| random start, 40 epochs | 83.3% | 68.8% | 14.5 |
| pruned weights, 40 epochs (stops early, about 28) | 83.5% | 67.5% | 16.0 |

- **Result:** random start has higher RAF-DB accuracy in **all six** seed pairs (about +0.7 at 15 epochs, +1.4 at 40), so it is not just a schedule effect. But it needs the long schedule (at 15 epochs it is about 2.3 worse on FER+).
- **Honest limit:** seed-to-seed spread of the differences (0.5 to 0.9) is large next to the effect, so we report the **direction**, not a firm size.

## Extra 2: Decision margins and the INT8 loss
- **Doubt:** we guessed unseen images lie closer to decision boundaries so INT8 flips more of them. Untested.
- **Result:** margins **are** smaller on RAF-DB (per-tensor MobileNetV2 median 3.74 vs 4.46 on FER+); INT8 changes **11.3%** of its RAF-DB predictions vs **9.4%** on FER+. Margin explains **71%** of that extra for this model, and **21% to 80%** across the 8 models tested.
- On RAF-DB fewer flips fix a mistake (20% vs 32%), so the same number of flips costs more accuracy. Margin is **part** of the explanation, not all.

## Extra 3: Temperature scaling with a few labelled target images
- **Doubt:** a temperature from FER+ cannot fix RAF-DB calibration. What if we have a few labelled target images?
- **What we did:** fit T on 50, 200, 1,000 or all 12,271 labelled images of the RAF-DB **training** split (never the test split; 10 random draws) and measured ECE on RAF-DB test.
- **Result (ResNet-18, RAF-DB test ECE):** none 0.250 → T from FER+ 0.151 → 50 images 0.058 → 200 images 0.049 → all 0.046. Fitted T ≈ 3.8 on RAF-DB vs 2.15 on FER+. For every model, **200 labelled images land within about 0.01 of the all-data value**.
- **Caveat:** uses target labels for one number, so no longer zero-shot. It changes no weights and no predictions.

## Extra 4: Stress test with degraded inputs
- **Doubt:** does compression make models more fragile to simple degradations?
- **What we did (`stress_test.py`):** corrupted FER+ test images with five fixed, seeded changes: **blur** (Gaussian σ = 1.5 px), **darkening** (pixels × 0.3), **occlusion** (random 16×16 black square), **JPEG** (quality 10), **noise** (Gaussian, sd 25). Scored FP32 and INT8 versions of 6 configurations on the same images (3 seeds).

| Accuracy change (points) | Blur | Dark | Occlusion | JPEG | Noise |
|---|---|---|---|---|---|
| ResNet-18 FP32 | −23.9 | −5.2 | −10.6 | −18.3 | −43.3 |
| ResNet-18 INT8 per-channel | −24.0 | −6.9 | −10.6 | −18.5 | −43.4 |
| MobileNetV2 FP32 | −29.1 | −6.0 | −10.0 | −26.1 | −46.1 |
| MobileNetV2 INT8 per-tensor | −31.1 | **−19.2** | −10.8 | −23.2 | −43.9 |
| MobileNetV2 INT8 per-channel | −29.1 | −9.8 | −10.4 | −25.6 | −45.9 |
| MobileNetV2 + KD, INT8 per-tensor | −31.2 | **−28.4** | −11.2 | −21.5 | −44.2 |
| Mini-Xception FP32 | −23.2 | −9.8 | −11.4 | −20.1 | −35.0 |
| Mini-Xception INT8 per-channel | −23.2 | −10.9 | −11.3 | −20.3 | −35.6 |

- All models lose a lot (5 to 46 points), so the question is whether the **compressed version loses more than its own FP32 original**. For per-channel INT8 of ResNet-18 and Mini-Xception: no (within about 2 points). The one real exception is **per-tensor INT8 MobileNetV2 on dark images**.
- **Cause not tested.** Our guess: dark images give activations far below the calibrated range, where a coarse per-tensor grid is least accurate (a hypothesis).
- **Caveat:** synthetic, one severity each, FER+ only.

## Extra 5: Reverse direction (train on RAF-DB, test on FER+)
- **Doubt:** do all findings depend on the one direction FER+ → RAF-DB?
- **What we did (`run_reverse.ps1`, `reverse_analysis.py`):** trained on 90% of RAF-DB's training split (11,045 images), validated on the other fixed 10%, tested on RAF-DB test (same dataset) and zero-shot on FER+ PrivateTest. Same three models and seeds. 21 training runs and 36 INT8 models.
- **Result:** gaps much bigger (26 to 29 points; ResNet-18 78.5% on RAF-DB vs 51.1% on FER+). Mini-Xception, with the smallest forward gap, now has the largest (29.0 vs 12.2). Pruning, distillation and ResNet-18 INT8 again leave the gap within noise.
- **The twist:** per-tensor INT8 on MobileNetV2 changed the gap by **+1.62** forward but **−2.83** in reverse. INT8 hurts MobileNetV2 more on the **RAF-DB test images in both directions** (−3.60 when RAF-DB is unseen, −5.84 when it is the training dataset). So the extra damage follows the RAF-DB images, **not** "being unseen".
- Which emotions fail also depends on direction (in reverse, neutral falls to about 0.34 recall on FER+; surprise is best at 0.87).
- **Caveats:** the directions also differ in input quality; (T, α) not re-tuned; unseen accuracy varies more between seeds.

## Extra 6: Why does per-tensor INT8 hurt MobileNetV2, and why more on RAF-DB?
Four tests on MobileNetV2 (3 seeds):
- **(a) Weights or activations?** Simulated 8-bit rounding in PyTorch (validated against real INT8). **Rounding the weights with one scale per tensor causes most of the loss** (FER+ 1.3, RAF-DB 2.6, dark FER+ 12.8 points). Per-channel costs almost nothing. Rounding activations alone costs little (0.2 / 1.1 / 2.4).
- **(b) Equalise the weight ranges.** *Cross-layer equalisation* scales each channel in one layer by 1/s and the matching channel in the next layer by s, so the network computes the same function but channel ranges are balanced. It needs ReLU instead of ReLU6 (changes accuracy by ≤ 0.1; an un-equalised ReLU model is the control). Layers beyond 100× dropped from 8 to 2. Per-tensor loss fell on FER+ (2.4 → 0.8) and dark FER+ (16.0 → 8.7), but on RAF-DB only 3.6 → 2.7: a partial fix.
- **(c) Calibration images.** Calibrating on 300 images of the **other** dataset changed nothing (4.03 vs 3.99).
- **(d) Image properties.** RAF-DB test images are softer (sharpness 10.9 vs 13.1) and lower in contrast (48 vs 54). Sharpening and adding contrast to RAF-DB reduced the per-tensor loss 3.59 → 2.36; blurring and lowering contrast on FER+ raised it 2.01 → 3.30 (every seed). The dataset difference went from +1.58 to −0.95. So **the loss follows soft, low-contrast images, not the shift**, which also explains why darkening (which cuts contrast by 70%) is the worst case.
- **Reading (not tested directly):** per-tensor weight rounding adds roughly fixed noise; images with a weaker signal lose more accuracy to it.

## Extra 7: A training recipe that removes the per-tensor INT8 loss ("our method")
- **Idea:** Extra 6 found two causes, so we built one fix for each and tested them alone and together.
- **Part A (fix the weights):** balance channel ranges (equalisation), then fine-tune briefly **while the weights are already rounded to 8 bits with one scale per tensor** inside the training step (the gradient passes straight through the rounding: the "straight-through estimator"). The model learns to live with the rounding it will meet later.
- **Part B (fix the images):** train with much wider contrast, brightness and blur ranges than ±20% (`P1_AUG=wide`).
- **Pre-registered success criterion** (written and committed to git, commit 391e442, *before running anything*): per-tensor INT8 must lose at most 0.5 points on FER+ and 1.0 on RAF-DB, with FP32 accuracy within 0.5. The fine-tune learning rate was chosen on validation data only (3e-5).
- **Result (3 seeds): Part A and A + B succeed; Part B alone fails.** Losses on FER+/RAF-DB: plain INT8 2.01/3.59; equalisation only 0.76/2.74; Part B 1.37/2.10; Part A −0.32/0.84; **A + B −0.02/0.45**. The 2.4 MB per-tensor INT8 model reaches 82.6% (FER+) and 65.3% (RAF-DB), as accurate as the 8.9 MB FP32 baseline (82.1% and 64.5%).
- **Which part matters:** Part A. A control (equalise and fine-tune **without** rounding) gets only 0.55/1.97, so it is the rounding-in-the-loop training that fixes it. Part B makes results steadier across seeds and gives a big gain on blurred and dark images.
- **Honest limits:** each ingredient is a known technique (equalisation, quantization-aware training, augmentation), so the claim is a diagnosis-driven combination with a full ablation, not a new algorithm; only MobileNetV2, 3 seeds, forward direction; lr tuned on one seed.

## What the extras changed in the story
The main conclusions stand, with one **correction**: the MobileNetV2 INT8 loss is tied to RAF-DB images, not to the unseen role. They also showed: the scratch result is robust in direction; INT8 damage on unseen data has a measured partial explanation; calibration under shift is cheap to repair with a few target labels; and per-tensor MobileNetV2 is a general fragility (it shows up on dark images too).

---

# 18. Every file and folder: what it is for

## 18.1 Top-level folder `mood_identification/`

| File | What it is |
|---|---|
| `CLAUDE.md` | The working rules for the project (setup, rules, "explain one step then wait"). |
| `P1_Complete_Step_by_Step_Project_Plan.md` | The master plan (source of truth). |
| `TIMELINE_1_14_NOV.md` | The 14-day compressed schedule with gates, cut-order and extras. |
| `PROGRESS.md` | Chronological log of everything done. |
| `DECISIONS.md` | Every meaningful choice and why. |
| `FLOW.md` | Map of files and functions and the order they run. |
| `COMMANDS.md` | The commands in order. |
| `PROJECT_EXPLAINED.md` | An earlier beginner explanation (some lines are older than this guide). |
| `chat_conversation.md` | The exported old chat that produced the plan (literature scan, P1 to P5, choice of P1, papers). |
| `01_*.md` to `04_*.md` | Study guides for papers 1 to 4 (Hinton, Mini-Xception, Li pruning, Jacob INT8). |
| `p1-fer-compression/` | All the code and results. |

## 18.2 Inside `p1-fer-compression/`

| Item | What it is |
|---|---|
| `data/raw/` | Downloaded originals (never edited): RAF-DB, FER2013 CSV, FER+ labels. |
| `data/processed/` | `ferplus_48.npz` and `rafdb_48.npz`: the clean arrays used by all code. (An `.npz` is a zipped bundle of NumPy arrays.) |
| `src/` | All the Python code (Section 18.3). |
| `run_*.ps1` | PowerShell launchers that run groups of experiments (Section 18.4). |
| `runs/` | One folder per trained model (not tracked by git). |
| `results/` | Tables (CSV) and `figures/`. |
| `notes/` | Reading notes, weekly findings, recipe, pre-registration. |
| `report/` | `report_src.md` (text with placeholders), `report.md` (built), `export/` (Word, PDF, HTML, slides PDF, `style.html`). |
| `logs/` | Training logs (not tracked). |
| `README.md` | Environment, data, and the command for each table. |
| `DECISIONS.md` | Hardware table, class mapping, conventions. |
| `requirements.txt` | Exact package versions. |
| `.venv/` | The private Python environment. |
| `.env` | The Kaggle token (git-ignored; never print or share it). |
| `.gitignore` | Excludes the token, `.venv`, data, runs and model files. |

## 18.3 The code in `src/` (28 Python files)

**Data preparation**
| File | What it does |
|---|---|
| `prep_ferplus.py` | Reads FER2013 + FER+ labels, keeps 7-class winners without ties, flags duplicates → `ferplus_48.npz`. |
| `prep_rafdb.py` | Reads RAF-DB images, converts to gray, shrinks to 48×48, maps labels → `rafdb_48.npz`. |
| `inspect_ferplus.py` | Sample grid, duplicate counts, majority baseline (a check, not part of the pipeline). |
| `compare_datasets.py` | Figure comparing FER+ and RAF-DB faces. |
| `data.py` | Loaders: keeps each split on the GPU, augments, resizes, normalises; `make_loaders(...)`. Contains `gpu_augment` and the CPU reference loader. |

**Models and training**
| File | What it does |
|---|---|
| `models.py` | `build_model(name)` for `mini_xception`, `resnet18`, `mbv2`. |
| `train.py` | Training: plain, distillation (`kd_loss`), pruned-model fine-tuning; self-tests (`--selftest`, `--kdtest`). |
| `evaluate.py` | Metrics (`compute_metrics`), run-and-save (`evaluate_run`), reload (`reload_metrics`). |
| `profiling.py` | Parameters, FLOPs, ONNX export and check, CPU latency. (It is called `profiling.py` and not `profile.py` because `profile` clashes with a Python module.) |

**Compression**
| File | What it does |
|---|---|
| `prune.py` | ℓ1 filter pruning, sensitivity test, exactness check. |
| `quantize.py` | ONNX Runtime INT8 (per-channel / per-tensor), FP32-ONNX check, calibration. |
| `weight_range.py` | Per-channel weight ranges (the MobileNetV2 diagnosis). |
| `latency_idle.py` | Final CPU latencies on an idle machine. |

**Analysis and reporting**
| File | What it does |
|---|---|
| `analysis.py` | All tables: baselines, KD grid and finals, pruning, quant, pipelines, master, shift gap with bootstrap, extra scratch. |
| `calibration.py` | Temperature scaling and reliability diagrams. |
| `figures.py` | Final figures. |
| `build_report.py` | Fills `report_src.md` placeholders from the CSVs → `report.md`. |
| `audit_numbers.py` | Recomputes 179 quoted numbers from the CSVs; must say 0 mismatches. |

**Extras**
| File | Extra | What it does |
|---|---|---|
| `margin_analysis.py` | 2 | Decision margin vs INT8 flips. |
| `temperature_target.py` | 3 | Temperature from a few labelled target images. |
| `stress_test.py` | 4 | Blur/dark/occlusion/JPEG/noise tests. |
| `reverse_analysis.py` | 5 | Tables for the reverse direction. |
| `equalize.py` | 6 | Cross-layer equalisation (BN folded, ReLU swap). |
| `quant_diagnosis.py` | 6 | Simulated quantization: weights vs activations. |
| `input_props.py` | 6 | Image-property interventions (sharpness, contrast). |
| `ext6_analysis.py` | 6 | Tables for Extra 6. |
| `robust_int8.py` | 7 | Equalise + fine-tune with fake-quantised weights (`FQWeight`, straight-through). |
| `m6_analysis.py` | 7 | Ablation table and the pre-registered verdict. |
| `demo.py` | demo | Same face through the original and compressed models (size, speed, prediction); `--per-emotion N` table. See `DEMO_GUIDE.md`. |
| `demo_steps.py` | demo | The maths of the project step by step on one real face and the real models (10 parts). See `DEMO_GUIDE.md`. |

## 18.4 The launcher scripts

| Script | What it runs |
|---|---|
| `run_baselines.ps1` | 3 models × seeds 0 to 2 (9 runs); skips finished ones. |
| `run_kd_grid.ps1` | The 24-run distillation grid. |
| `run_kd_finals.ps1` | Best (T, α) per student, seeds 0 to 2. |
| `run_prune_ft.ps1` | 8 pruned fine-tunes (seed 0). |
| `run_prune_more.ps1` | Seeds 1 and 2 plus the controls. |
| `run_quant.ps1` | INT8 for baselines, KD finals and pruned runs. |
| `run_extra_scratch.ps1` | Extra 1. |
| `run_reverse.ps1` | Extra 5 (`-Phase base`, `kd`, `prune`, `quant`). |
| `run_cle.ps1` | Extra 6: equalised model + INT8. |
| `run_calib_domain.ps1` | Extra 6: calibration on the other dataset. |
| `run_m6.ps1` | Extra 7 (`-Phase B`, `grid`, `main`, `control`). |

## 18.5 Notes and results

- `notes/week1.md`, `week6_findings.md` (9 findings), `recipe.md`, `paper5_emoxnetlite.md`, `paper6_kd_fer.md`, `paper7_survey.md`, `m6_preregistration.md`.
- `results/` main tables: `baseline_table.csv`, `kd_grid_runs.csv`, `kd_finals_table.csv`, `prune_table.csv`, `quant_table.csv`, `pipeline_table.csv`, `master_results.csv`, `shift_analysis.csv`, `per_class_change.csv`, `temperature_scaling.csv`, `latency_idle.csv`, `weight_ranges.csv`; extras: `extra_scratch.csv`, `margin_analysis.csv`, `temperature_target.csv`, `stress_test.csv`, `reverse_*.csv`, `cle_*.csv`, `calib_domain.csv`, `input_props.csv`, `quant_diagnosis.csv`, `m6_*.csv`. `kd_best.txt` and `teacher.txt` hold the chosen settings.

## 18.6 What is inside a run folder
`runs/<model>_<method>_<settings>_s<seed>/` contains: `config.json` (all settings and profile), `best.pt` (best checkpoint), `metrics.json`, `history.json`, `logits_val.npy`, `logits_test_ferplus.npy`, `logits_test_rafdb.npy`, `labels_*.npy`, `dup_*.npy`, `model.onnx`, `profile.json`, and INT8 sub-folders.

**Naming:** `mbv2_kd_T4_a0.5_s1` = MobileNetV2, distillation, T=4, α=0.5, seed 1. `resnet18_p50skip_kd_s0` = ResNet-18 pruned 50% with the skip rule, KD fine-tune, seed 0. `extra_*`, `rev_*`, `cle_*`, `m6_*` = extras. INT8 folders: `int8_pt_minmax_n300_c0` (`pt` = per-tensor, `pc` = per-channel, `n300` = 300 calibration images, `c0` = calibration seed). **67 main runs** plus 6 `extra_*` and 21 reverse-direction runs.

---

# 19. The code flow, from start to end

## 19.1 The big picture

```
raw files ─► prep_ferplus.py / prep_rafdb.py ─► data/processed/*.npz
                                                    │
                                                    ▼
                                data.py (make_loaders: GPU loaders + augmentation)
                                                    │
        models.py (build_model) ───────────────────►│
                                                    ▼
                                      train.py  (loop: forward, loss, backward, step, validate)
                                         │  uses kd_loss + frozen teacher when --method kd
                                         │  uses prune.py when --prune-ratio is given
                                         ▼
                                  runs/<run>/best.pt
                                         │
                       evaluate.py (evaluate_run)  ─► logits_*.npy, labels_*.npy, metrics.json
                       profiling.py (profile_model) ─► model.onnx, profile.json
                                         │
                                         ▼
                      quantize.py ─► int8_*/model_int8.onnx + its own logits and metrics
                                         │
                                         ▼
 analysis.py / calibration.py / figures.py / margin_analysis.py / ... ─► results/*.csv, results/figures/*
                                         │
                                         ▼
                      build_report.py ─► report/report.md ─► pandoc/Edge ─► report.docx, report.pdf
                      audit_numbers.py ─► checks quoted numbers against the CSVs
```

## 19.2 Inside one training run (`python src/train.py --model mbv2 --seed 0`)
1. `set_seed(seed)` fixes the randomness.
2. `data.make_loaders(batch_size, seed, channels)` reads both `.npz` files, puts each split on the GPU and returns four loaders: `train`, `val`, `test_ferplus`, `test_rafdb`.
3. `models.build_model(name)` builds the network.
4. AdamW and a cosine learning-rate schedule are created.
5. **Each epoch:** for each batch, the train loader augments (`gpu_augment`) and finishes (`_finish`: resize 64, normalise, channels) → forward pass → `compute_loss` (cross-entropy; or `kd_loss` with the frozen teacher's logits) → backward → step. Then `val_accuracy`; keep the best checkpoint as `best.pt`; stop early if no improvement for 8 epochs.
6. Reload `best.pt` → `evaluate.evaluate_run`: for val, FER+ test and RAF-DB test, `predict_logits` → save `logits_<split>.npy`, `labels_<split>.npy`, `dup_<split>.npy` (FER+ only) → compute metrics on the full and de-duplicated sets → `metrics.json`.
7. `profiling.profile_model` → export ONNX, measure latency, count FLOPs and parameters, verify the ONNX file → `model.onnx`, `profile.json`.
8. Write `config.json` and `history.json`.

## 19.3 Distillation run
Same loop, but `--method kd --T --alpha --teacher`. `load_teacher` loads the frozen teacher (`eval`, no gradients). For each batch, `teacher_forward` gets the teacher's logits (expanding 1 → 3 channels if the student is Mini-Xception), and `compute_loss(method="kd")` calls `kd_loss`.

## 19.4 Pruned run
`prune.prune_resnet18(model, ratios, mode, seed)` → deep copy → for each block `prune_block_conv1` (`choose_keep` ← `filter_scores`) builds smaller conv1/bn1/conv2 → then fine-tuning goes through the same `train.py` (`--prune-ratio 0.5 --prune-rule skip --method kd --lr 1e-4 --epochs 15`). Controls: `--prune-mode random`, `--scratch`.

## 19.5 INT8 path (`python src/quantize.py --run <run>`)
`runs/<run>/model.onnx` → check against saved PyTorch logits (`check_fp32`) → `quant_pre_process` → `quantize_static` (QDQ, `CalibReader` feeds 300 training images) → `run_session` on val / FER+ / RAF-DB at batch 1 → `runs/<run>/int8_<tag>/{model_int8.onnx, logits_*.npy, metrics.json, quant.json}`. The FP32 ONNX reference is cached in `runs/<run>/ort_fp32/`.

## 19.6 From runs to the report
`analysis.py` scans `runs/*`, reads `config.json` and `metrics.json` (`load_run`), writes the CSV tables → `figures.py` makes figures → `build_report.py` replaces placeholders such as `{{table quant}}` in `report_src.md` with numbers from the CSVs → `report.md` → pandoc/Edge produce `.docx`, `.html`, `.pdf` → `audit_numbers.py` double-checks the numbers.

## 19.7 Extras flow
- **Extra 5:** environment variable `P1_DIRECTION=reverse` makes `data._load_arrays` train on RAF-DB (`run_reverse.ps1` sets it). `analysis.py` ignores `rev_` runs; `reverse_analysis.py` handles them.
- **Extra 6:** `equalize.py` (BN folded, ReLU, equalised → `runs/cle_mbv2_*` ONNX) → `run_cle.ps1` (INT8); `run_calib_domain.ps1` (`quantize.py --calib-source`); `input_props.py`; `quant_diagnosis.py`; `ext6_analysis.py`.
- **Extra 7:** `P1_AUG=wide` selects wide augmentation in `data.gpu_augment` → `run_m6.ps1 -Phase B`; `robust_int8.py` (equalize functions + weight fake-quant fine-tune) → `runs/m6_{A,AB,A0}_s*` → `quantize.py` → `m6_analysis.py`.

---

# 20. Every command you should know

Run from the `p1-fer-compression` folder in **PowerShell**, with the project's Python. If `python` cannot import ONNX Runtime, you are using the wrong Python: use `.venv\Scripts\python.exe`.

## 20.1 Setup and environment
```powershell
nvidia-smi                                                   # GPU, memory, driver
Get-CimInstance Win32_Processor | Select Name,NumberOfCores,NumberOfLogicalProcessors   # CPU
python --version
python -m venv .venv                                         # create the environment
.venv\Scripts\Activate.ps1                                   # activate it (if blocked: Set-ExecutionPolicy -Scope Process Bypass)
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install numpy pandas scikit-learn scipy matplotlib seaborn tqdm pillow opencv-python onnx onnxruntime fvcore pyyaml kaggle
pip freeze > requirements.txt                                # save exact versions
python -c "import torch, onnxruntime; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), onnxruntime.__version__)"
```

## 20.2 Folder and git
```powershell
New-Item -ItemType Directory -Force p1-fer-compression
git init
git status
git add -A
git commit -m "Day N: <what>"
git log --oneline                                            # list of commits
git tag                                                      # list of tags
```

## 20.3 Datasets
```powershell
$env:KAGGLE_API_TOKEN = ((Get-Content .env | Select-Object -First 1) -split '=',2)[1].Trim()    # load the token for this session only
.venv\Scripts\kaggle.exe datasets download -d shuvoalok/raf-db-dataset -p data/raw/rafdb --unzip
git clone https://github.com/microsoft/FERPlus data/raw/FERPlus
python src/prep_ferplus.py                                   # → data/processed/ferplus_48.npz
python src/prep_rafdb.py                                     # → data/processed/rafdb_48.npz
python src/inspect_ferplus.py                                # samples, duplicates, majority baseline
python src/compare_datasets.py                               # FER+ vs RAF-DB figure
```

## 20.4 Self-checks (all must PASS)
```powershell
python src/data.py                   # loader checks and augmented-batch figure
python src/evaluate.py               # metric checks and save/reload check
python src/profiling.py              # params/FLOPs/ONNX/latency check
python src/models.py                 # Mini-Xception parameter count and shapes
python src/train.py --selftest       # overfit-128 check
python src/train.py --kdtest         # 5 distillation unit tests
python src/prune.py --selftest       # 5 pruning checks
```

## 20.5 Training
```powershell
python src/train.py --model mini_xception --seed 0                          # one baseline (~5 min)
powershell -File run_baselines.ps1                                          # all 9 baselines
python src/analysis.py baselines                                            # baseline table, teacher choice, per-class plot
python src/train.py --model mini_xception --method kd --T 4 --alpha 0.5     # one distillation run
powershell -File run_kd_grid.ps1                                            # 24-run grid
python src/analysis.py kd_grid                                              # heatmaps, best (T, alpha) by validation
powershell -File run_kd_finals.ps1                                          # finals, seeds 0-2
python src/analysis.py kd_finals
```

## 20.6 Pruning
```powershell
python src/prune.py --sensitivity                                           # per-block sensitivity
powershell -File run_prune_ft.ps1                                           # 8 pruned fine-tunes, seed 0
powershell -File run_prune_more.ps1                                         # seeds 1-2 and controls
python src/analysis.py prune_grid
python src/analysis.py prune_summary                                        # → results/prune_table.csv
python src/train.py --model resnet18 --prune-ratio 0.5 --method kd --lr 1e-4 --epochs 15 --patience 5
#   add --prune-rule skip, --prune-mode random, or --scratch for the variants and controls
```

## 20.7 Quantization
```powershell
python src/quantize.py --check --run <run>                                  # FP32 ONNX vs saved PyTorch logits
python src/quantize.py --run <run>                                          # INT8 per-channel
python src/quantize.py --run <run> --per-tensor --calib-n 300 --calib-seed 0 --method minmax
powershell -File run_quant.ps1                                              # all INT8 models
python src/weight_range.py                                                  # → results/weight_ranges.csv
python src/analysis.py quant_table
```

## 20.8 Analysis, figures, report
```powershell
python src/latency_idle.py            # idle machine only → results/latency_idle.csv
python src/analysis.py pipelines
python src/analysis.py master         # → results/master_results.csv
python src/analysis.py shift          # bootstrap shift-gap intervals
python src/calibration.py             # reliability diagrams + temperature scaling
python src/figures.py                 # final figures
python src/build_report.py            # → report/report.md
python src/audit_numbers.py           # expect: 179 claims checked, 0 mismatches
pandoc -f markdown-blank_before_header report/report.md --resource-path=report -o report/export/report.docx
```
PDF: build an HTML with `pandoc -s --embed-resources` (header file `report/export/style.html`), then print it with Edge or Chrome headless (`--print-to-pdf`).

## 20.9 Extras
```powershell
powershell -File run_extra_scratch.ps1 ; python src/analysis.py extra_scratch    # Extra 1
python src/margin_analysis.py                                                     # Extra 2
python src/temperature_target.py                                                  # Extra 3 (GPU)
python src/stress_test.py                                                         # Extra 4 (~5 min, CPU)
powershell -File run_reverse.ps1 -Phase base                                      # Extra 5; then -Phase kd, prune, quant
python src/reverse_analysis.py
python src/equalize.py ; powershell -File run_cle.ps1                             # Extra 6
powershell -File run_calib_domain.ps1
python src/input_props.py ; python src/quant_diagnosis.py ; python src/ext6_analysis.py
powershell -File run_m6.ps1 -Phase B                                              # Extra 7; then -Phase grid, main, control
python src/m6_analysis.py
```

## 20.10 Latency protocol and troubleshooting
Plug in the laptop, "Best performance" mode, close other apps, 1 thread, batch 1, 50 warm-up + 500 runs, median of 3 repeats.
```powershell
nvidia-smi -l 2                              # watch GPU memory; if out of memory, lower batch 128 → 64
pip list | findstr -i "torch onnx"           # check installed versions
```

## 20.11 Handy "show me" commands if the professor asks for a demo
```powershell
.venv\Scripts\python.exe src\demo.py --emotion happy                  # demo 1: models side by side on real faces
.venv\Scripts\python.exe src\demo.py --per-emotion 20 --no-latency     # demo 1: % correct per emotion, FER+ vs RAF-DB
.venv\Scripts\python.exe src\demo_steps.py --part 9                     # demo 2: why per-tensor INT8 breaks MobileNetV2
```
Full instructions, expected output and a 5-minute script are in `DEMO_GUIDE.md`.

More commands:
```powershell
python src/train.py --model mini_xception --seed 0     # train the tiny model end to end
python -c "import sys; sys.path.insert(0,'src'); import evaluate; print(evaluate.reload_metrics('runs/<run_name>')['test_ferplus']['full']['accuracy'])"   # recompute a run's metrics from saved logits (evaluate.py itself has no --run option)
python src/quantize.py --run runs/<run_name>           # quantize a trained run
python src/analysis.py master                          # rebuild the master table
python src/audit_numbers.py                            # prove the report numbers match the data
```

---

# 21. Problems we hit and how we fixed them

| Problem | Cause | Fix |
|---|---|---|
| Saved data would not load | the split column was an object array (needs pickle) | store as fixed-width strings |
| PrivateTest rows vanished | width `U10` cut "PrivateTest" (11 characters) | widened to `U16` |
| Duplicates between train and test | FER2013 has repeated images | `dup_in_train` flag; report full and de-duplicated |
| Loading took 17 s per epoch | per-image CPU augmentation, Windows process start-up | augmentation on the GPU: 0.39 s |
| Worker processes crashed | a `lambda` in a transform cannot be pickled | standard transform |
| `profile.py` shadows Python's `profile` | name clash | named `profiling.py` |
| RAF-DB label order unknown | Kaggle copy has its own layout | verified by class sizes and by viewing faces |
| FLOPs guess in plan was off | plan said "a few million" | measured 9.6 M for the first layer, 148.5 M total |
| Low RAF-DB recall looked like a mapping bug | surprise, disgust, fear collapse | confusion matrices checked: genuine shift |
| Latency disturbed by other jobs | timed at the end of training runs | re-measured on an idle machine |
| KD grid looked flat | single seed, differences below noise | chose by validation, confirmed with 3 seeds |
| PDF of Paper 5 unreadable as text | fetch returned raw PDF | read as images; flagged numbers to double-check |
| INT8 MobileNetV2 lost accuracy; cause unclear | several suspects | changed one thing at a time; found the 100× to 1,640× weight-range spread |
| INT8 Mini-Xception slower | tiny model; quantize/dequantize overhead | reported honestly |
| ResNet-18 first-layer weight ratio looked huge | after BN folding some filters are near zero | excluded from interpretation, said so in the caption |
| PowerShell treats `$t` and `$T` as the same variable | PowerShell variable names are case-insensitive | the KD teacher got overwritten; those runs were redone |
| Four report edits silently did nothing | a helper function `R` clashed with a PowerShell alias | redone with the editor tool, numbers re-checked |
| Overstated sentences in the draft | written before the evidence | replaced with what the numbers show |
| Table numbers out of order after extras | recipe table renumbered | renumbered |
| `python` could not import ONNX Runtime | system Python is not the project's | use `.venv\Scripts\python.exe` |
| `quant_table` averaged ablation runs | an aggregation bug | fixed and tables regenerated identically |
| Report dagger references unverified | cited from memory | verified against primary sources (latest session) |

---

# 22. Limitations and honest caveats

- **Label noise:** even FER+ labels are crowd opinions; human agreement is far from perfect.
- **Tiny test classes:** disgust has 22 FER+ test images (17 de-duplicated), fear 92; per-class conclusions there are statistically weak.
- **Two datasets only:** FER+ and RAF-DB, in both directions (Extra 5), no third dataset. The directions also differ in input quality.
- **Third-party RAF-DB copy**, converted to grayscale 48×48; the real RAF-DB is colour and higher resolution.
- **One laptop CPU, one thread, ONNX Runtime only.** INT8 speed-ups depend on hardware; mobile CPUs may differ. Batched or multi-thread behaviour was not measured.
- **FLOPs ≠ speed.**
- **Mini-Xception has little room to shrink.**
- **Time-squeezed plan:** 14 days instead of 8 weeks; some claims rest on 3 runs.
- **Distillation grid used one seed** and its settings differ by less than noise; the 3-seed finals are the reliable numbers. Only one teacher (ResNet-18 seed 2), and every pruned model starts from it, so the seed variance of pruned models is understated.
- **No quantization-aware training in the main study**, only PTQ with 300 calibration images (Extra 7 uses weight fake-quantisation but only for MobileNetV2).
- **Extras are small experiments:** the scratch effect is small next to seed spread; margins explain 21 to 80% of extra INT8 damage; the temperature-from-target-labels result is not zero-shot; the stress test uses five synthetic corruptions at one severity on FER+ only; the cause of the dark-image failure is a hypothesis.
- **Zero-shot RAF-DB numbers** are not comparable with papers that train and test on RAF-DB (82 to 86%).
- **Literature coverage:** the survey (Paper 7) was read only in part; for Paper 6 only the article text was read, not its result tables.
- **Mini-Xception layer-by-layer structure** was not checked against Figure 3 of the paper (only the parameter count matches).
- **Not a clinical or psychological tool:** the model labels facial appearance, not a person's real feelings.

---

# 23. Questions a professor may ask, with answers

## A. The project in general
1. **What is your project about?** Compressing facial-expression models (distillation, pruning, INT8) and measuring what compression costs on the training dataset and on a different, unseen dataset.
2. **What is new?** A systematic audit of all three techniques, alone and combined, under dataset shift, with per-emotion, calibration and speed results. We did not find one in our searches (not exhaustively verified).
3. **What is the main finding?** Compression does not systematically widen the shift gap. ResNet-18 pruned by half and INT8-quantized is about 7× smaller and 7× faster with unchanged accuracy. The clear exception is per-tensor INT8 on MobileNetV2.
4. **Why is it useful?** It tells practitioners which compression is safe, which is not, and to test on target-like data before deploying.
5. **What are the three research questions?** Does compression widen the shift gap? Which emotions break first? How do the techniques combine in size, speed and accuracy?
6. **What is the "shift gap"?** FER+ test accuracy minus RAF-DB test accuracy.
7. **Why did you choose P1?** Safe, worthwhile, needs only basic papers; P5 was the fallback.
8. **Did you detect faces?** No. Datasets contain cropped faces. A real app would add a face detector.
9. **Can the model really read emotions?** No. It maps pixel patterns to the label annotators most often gave to similar images. Humans themselves agree only about 65% on FER2013.
10. **Why is "mood" in the title?** Loosely used; we classify momentary facial expressions.

## B. Software and tools
11. **Which language and why?** Python 3.11.4: standard for ML, all the libraries exist for it.
12. **Why PyTorch?** Widely used in research, pretrained ResNet-18 and MobileNetV2, GPU support, automatic gradients.
13. **Why ONNX and ONNX Runtime?** A portable format, a stable CPU engine for fair timing, and mature INT8 quantization tools.
14. **What is ONNX?** A standard model file format so one tool can export a model and another can run it.
15. **Why a virtual environment?** Keeps this project's package versions separate and reproducible.
16. **Why git?** Version history and proof of order of work (we committed the pre-registration before running Extra 7).
17. **Why is the code on a GPU?** Training needs a lot of parallel arithmetic; GPUs do this much faster. Speed tests use the CPU because that mimics small devices.
18. **What does fvcore do?** Counts the FLOPs of a model.
19. **Why PowerShell?** The machine is Windows; the plan's bash commands were translated.
20. **Which hardware?** i7-11800H (AVX-512 VNNI), 15.7 GB RAM, RTX 3050 4 GB, Windows 11.
21. **Why static, not dynamic, quantization?** Calibrated activation ranges allow a fully integer path, as in Jacob et al.

## C. Data
22. **Which datasets and why?** FER+ for training, validation and same-dataset test (cleaner multi-annotator labels); RAF-DB for a genuinely different test source.
23. **What is the difference between FER2013 and FER+?** Same images; FER+ has 10 crowd-worker votes per image instead of one noisy label.
24. **How many images?** FER+ after cleaning: 26,778 / 3,372 / 3,350. RAF-DB test: 3,068.
25. **How do you make a label from votes?** The class with the most votes; ties and non-7-class winners are dropped.
26. **Why drop ties?** There is no single clear label.
27. **What are the duplicates, and what did you do?** About 8% of val/test images are exact copies of training images. We kept the standard splits and report results on the full and de-duplicated sets.
28. **Is the dataset balanced?** No: neutral is largest; disgust (175 training images) and fear are rare. So we use macro-F1 and per-class recall.
29. **What does always predicting "neutral" give?** 36.8% on validation and 34.8% on test.
30. **Why is RAF-DB never used for training?** To measure real zero-shot robustness. (Extra 5 trains on it deliberately for the reverse direction; Extra 3 uses its training split for temperature only.)
31. **How did you check the RAF-DB label mapping?** Class sizes plus viewing 8 faces per folder.
32. **What is the RAF-DB license?** Academic, non-commercial, no redistribution; cite the original paper.

## D. Image processing
33. **Why grayscale?** FER+ is grayscale; matching removes colour as a source of difference.
34. **How does grayscale work mathematically?** L = 0.299R + 0.587G + 0.114B (weights reflect the eye's sensitivity).
35. **Why shrink RAF-DB to 48×48?** So pixel format/sharpness is not mistaken for dataset shift.
36. **Which shrinking method and why?** Area averaging (BOX): keeps the whole face, anti-aliased, similar blur to FER+.
37. **Why resize to 64×64?** The networks halve the size several times; 48 would shrink too much. Upscaling adds no information.
38. **Which resize method and why?** Bilinear: smooth, cheap, standard; weighted average of the four nearest pixels.
39. **How does bilinear work?** First blend horizontally between neighbours, then vertically, weighting by distance.
40. **Why normalise to −1…1?** Centred inputs with a small spread make training stable.
41. **Did you crop anything?** No.
42. **What augmentation did you use and why?** Flip, ±10° rotation, ±4 px shift, brightness and contrast ±20% to reduce overfitting; training images only.
43. **How does rotation work?** A rotation matrix maps each output pixel back to an input position; bilinear blending reads the value.
44. **How does contrast work?** new = (x − mean) × factor + mean.
45. **Why do augmentation on the GPU?** 17 s per epoch on CPU vs 0.39 s on GPU.
46. **Is validation/test data augmented?** Never.

## E. Models and training
47. **Which models and why?** ResNet-18 (big, prunable), MobileNetV2 (medium, depthwise), Mini-Xception (tiny).
48. **How many parameters?** 11.18 M, 2.23 M, 56,951.
49. **What is transfer learning?** Starting from ImageNet-trained weights, then fine-tuning.
50. **Why is Mini-Xception trained from scratch?** It was designed to be trained from scratch (as in its paper), so we follow that.
51. **What is a convolution?** A small filter slides over the image, multiplying and adding; each position gives one output number.
52. **What is ReLU?** max(0, x). Adds non-linearity.
53. **What is batch normalisation?** Re-centres and re-scales each channel to stabilise training; at test time it is a fixed multiply-add that can be folded into the previous convolution.
54. **What is a residual connection?** output = F(x) + x; helps gradients flow in deep networks.
55. **What is depthwise-separable convolution?** A depthwise filter per channel plus a 1×1 mixing convolution: about 8× fewer weights for 3×3, 64→64.
56. **What is global average pooling?** Averages each feature map to one number; no parameters.
57. **What is softmax / cross-entropy?** Softmax turns scores into probabilities; cross-entropy is −log of the probability given to the true class.
58. **Which optimiser and learning rate?** AdamW, weight decay 1e-4; 1e-3 for Mini-Xception, 3e-4 for pretrained models, cosine schedule.
59. **What is an epoch, a batch?** One pass over the data; a group of 128 images.
60. **What is early stopping?** Stop when validation accuracy has not improved for 8 epochs (max 40).
61. **Why seeds 0, 1, 2?** To measure the noise from random starts.
62. **What is the overfit-128 test?** Training on 128 images must reach about 100%, proving the training code works.
63. **How did you pick the teacher?** ResNet-18 seed with the best validation accuracy (seed 2, 84.76%).
64. **Did you ever choose anything on a test set?** No.

## F. Distillation
65. **What is distillation?** A student learns from a teacher's soft probabilities as well as the true label.
66. **What does temperature do?** Softens the distribution so small probabilities become visible.
67. **Why multiply by T²?** To keep the soft term's gradient the same size when T changes.
68. **What are T and α?** T = softness; α = weight on the teacher term.
69. **Which values did you choose?** MobileNetV2 T=4, α=0.7; Mini-Xception T=2, α=0.3, by validation.
70. **Why is the teacher frozen?** It only provides targets; it should not change.
71. **Did distillation help?** About +1 point on FER+; narrows MobileNetV2's gap (−1.43); makes calibration slightly worse.
72. **How does your work relate to Paper 6?** They use a teacher weight of 0.3 for classification plus valence/arousal regression on AffectNet; we do classification only (no such labels) and add dataset-shift, pruning and INT8.

## G. Pruning
73. **What is pruning?** Removing weak parts of the network, then fine-tuning.
74. **Why remove whole filters?** The network really becomes smaller and faster with no special libraries.
75. **How do you rank filters?** By ℓ1 norm: sum of absolute weights.
76. **Why only the first convolution in each block?** The second convolution and shortcut must keep matching channels for the residual addition.
77. **What is the "skip" rule?** Leave `layer2.0` and `layer3.0` unpruned because the sensitivity test showed they are fragile.
78. **What did the controls show?** Random filters were about 1 point worse than ℓ1; a scratch-trained small model did as well on FER+ and better on RAF-DB.
79. **How did you prove pruning is exact?** The pruned network equals the original with those filters zeroed (difference 5e-15).
80. **What did pruning cost?** 50%: nothing measurable; 70%: about 2 points.
81. **Did pruning change the gap?** No (all intervals include zero).

## H. Quantization
82. **What is INT8 quantization?** Storing numbers as 8-bit integers instead of 32-bit floats.
83. **What are scale and zero-point?** r = S(q − Z): S = step size, Z = integer for real zero.
84. **Per-tensor vs per-channel?** One scale for a whole layer vs one per output channel.
85. **Why does MobileNetV2 fail per-tensor?** Some channels have weights 100× to 1,640× smaller than others; one scale rounds them to zero.
86. **What is calibration?** Running 300 training images to find activation ranges; never test images.
87. **Why did Mini-Xception get slower?** Quantize/dequantize overhead exceeds the savings for such a tiny model.
88. **Why do you fold batch norm?** It becomes part of the convolution weights, leaving nothing to quantize separately.
89. **What is PTQ vs QAT?** Quantize after training vs simulate rounding during training.
90. **Why might INT8 not speed things up?** It needs fast integer instructions and enough work per layer.
91. **How did you fix the per-tensor MobileNetV2 loss?** Extra 7: equalise weights, then fine-tune with weight rounding in the loop (+ wide augmentation): loss −0.02 on FER+, 0.45 on RAF-DB.

## I. Metrics and statistics
92. **Why macro-F1 and per-class recall?** Rare classes hide in accuracy.
93. **What is ECE?** The average gap between confidence and accuracy over confidence bins.
94. **What is temperature scaling?** One number T dividing logits to fix over-confidence; never changes predictions.
95. **Why is FLOPs not speed?** Memory movement and software efficiency matter.
96. **How do you measure latency?** ONNX Runtime, batch 1, 1 thread, 50 warm-up + 500 timed runs, median of 3 repeats, idle machine.
97. **What is the bootstrap?** Resample the test images with replacement 1,000 times to see how much a result wobbles; its 2.5% and 97.5% percentiles form a 95% interval.
98. **Why "paired"?** Both models are scored on the same resampled images, so image difficulty cancels.
99. **When is a change "real"?** When the 95% interval excludes zero.
100. **What is a decision margin?** Top logit minus second logit; small margins flip easily.

## J. Results and interpretation
101. **Which emotions break first?** Surprise, disgust and fear collapse on RAF-DB for every model, before and after compression. Compression adds damage mainly to borderline classes (angry/fear at 70% pruning; sad/angry/happy for per-tensor INT8).
102. **Why does compression leave the gap alone?** The gap comes from the data (different cameras, faces, labelling), not the weights.
103. **Is "scratch beats pruning" reliable?** The direction held in all six seed pairs, but the size is small versus seed noise.
104. **Is using RAF-DB training labels for temperature cheating?** It would be for a zero-shot accuracy claim, so it is a separate experiment, stated as not zero-shot, uses only the training split, and changes no predictions.
105. **What did the reverse direction show?** Gaps are bigger and rankings change; the MobileNetV2 INT8 gap change flips sign; the extra loss follows RAF-DB images, not the unseen role.
106. **What is your best model?** Pipeline A: 6.3 MB, 0.61 ms, 83.7% FER+, 67.4% RAF-DB.
107. **What would you do next?** Third dataset, quantization-aware training for more models, real-device latency, per-seed teachers.

## K. Process and honesty
108. **How did you avoid fooling yourself?** Selection on validation only; fixed seeds; saved logits; a freeze before extras; a pre-registered success criterion; a numbers audit; honest limitations.
109. **What does "pre-registered" mean?** The success criterion was written and committed to git before running the experiment.
110. **How do you know the report numbers are right?** The report is generated from CSV files, and `audit_numbers.py` rechecks 179 quoted numbers (0 mismatches).
111. **How can someone reproduce your results?** README + `requirements.txt` + fixed seeds + the commands in Section 20.
112. **What went wrong along the way?** See Section 21 (for example, PowerShell variable case-insensitivity overwrote the KD teacher and those runs were redone).

---

# 24. Glossary

| Term | Meaning |
|---|---|
| FER | Facial expression recognition |
| Logit | Raw output score before softmax |
| Softmax | Turns scores into probabilities that sum to 1 |
| Cross-entropy | Loss = −log p_true |
| KL divergence | How different two probability lists are |
| Teacher / student | Big supervising model / small learning model |
| Temperature T | Softness knob in distillation |
| Soft label | A probability vector used as target |
| Filter / kernel | A small learned window producing one output channel |
| Channel | One 2-D layer of numbers in a feature map |
| Pruning | Deleting weights or filters |
| Fine-tuning | Continuing training of a pretrained or pruned model with a low learning rate |
| Quantization | Storing numbers with fewer bits |
| PTQ / QAT | Post-training quantization / quantization-aware training |
| Calibration data | Images used to find activation ranges for quantization |
| Calibration (model) | Whether confidence matches accuracy |
| ECE | Expected calibration error |
| Macro-F1 | Average F1 over classes |
| Recall | Share of a class's images that are found |
| Precision | Share of predicted-class images that are right |
| Dataset / domain shift | Test data differs from training data |
| Augmentation | Random alteration of training images |
| Transfer learning | Start from weights trained on another task |
| ONNX / ONNX Runtime | Portable model format / engine that runs it |
| Latency | Time for one forward pass |
| FLOP | One multiply-add (our convention) |
| Seed | Number that fixes randomness |
| Majority baseline | Accuracy of always guessing the commonest class |
| Bootstrap CI | Confidence interval from resampling the test set |
| Shift gap | FER+ test accuracy − RAF-DB accuracy |
| Per-tensor / per-channel scale | One INT8 scale per layer / per output channel |
| Depthwise convolution | One filter per input channel |
| QDQ | Quantize–dequantize format of an INT8 ONNX model |
| MinMax calibration | Ranges from the smallest and largest values seen |
| Reliability diagram | Accuracy vs confidence per bin |
| Margin | Top logit minus second logit |
| Flip | INT8 answer differs from FP32 answer on the same image |
| Skip rule | Pruning rule that leaves `layer2.0` and `layer3.0` unpruned |
| Scratch control | Same small architecture trained from a random start |
| Stress test | Scoring on deliberately degraded images |
| Gate (A–D) | Checkpoints in the plan |
| Zero-shot (here) | Tested on a dataset never trained or tuned on |
| Straight-through estimator | Letting gradients pass through a rounding step as if it were the identity |
| Cross-layer equalisation | Rescaling channels in two consecutive layers to balance weight ranges without changing the function |
| Pre-registration | Writing the success criterion down (and committing it) before running the experiment |

---

# 25. Where we are now and what is left

**Done:** environment; both datasets; GPU loaders; metrics; profiler; three models; 9 baselines; distillation grid and finals; pruning (sensitivity, 30/50/70%, controls); INT8 for all finalists; diagnosis; pipelines; idle-machine latencies; shift-gap analysis; per-class and calibration; seven extras; full report (about 9,000 words of text plus 23 tables); 17-slide deck; README; audit (179 claims, 0 mismatches); Paper 6 notes; references verified; exports regenerated.

**Left (deadline is now 24 Nov 2026):**
1. ~~Fix stale documentation lines~~ (done 2026-11-26: `PROGRESS.md`, `FLOW.md`, `COMMANDS.md`, root `DECISIONS.md`, `PROJECT_EXPLAINED.md`).
2. Re-export Word/PDF/HTML after the reference clean-up (they still show the † marks).
3. Commit the latest changes and make a final git tag (a clean tree; `report/export/report.html` is untracked).
4. Rehearse the talk (about 1.5 to 2 minutes per slide) and use Section 23 as practice.
5. Re-run `python src/audit_numbers.py` after any further edit.
6. Slide artifact: the old online copy belongs to the previous account; use the local `slides.pdf`.
