# Compressing facial-expression models under dataset shift (FER+ → RAF-DB)

Code for the study *What compression costs facial-expression models under dataset shift: distillation, ℓ1 pruning and INT8 quantization*. Three models (ResNet-18, MobileNetV2, Mini-Xception) are trained on FER+ and tested on FER+ and, zero-shot, on RAF-DB. The report is `report/report.md` (built from `report/report_src.md`; Word, PDF and HTML copies are in `report/export/`).

## The study in brief
**Question.** Does compressing a facial-expression model (knowledge distillation, ℓ1 filter pruning, INT8 quantization) widen the gap between same-dataset accuracy (FER+ test) and unseen-dataset accuracy (RAF-DB test, never trained on)? Which emotions break first?

**Answer.**
- Pruning and INT8 do not widen the gap for ResNet-18. Pruning 50% of the filters, distilling and quantizing it takes it from 44.7 MB to 6.3 MB and from 4.14 ms to 0.61 ms (CPU, batch 1, 1 thread) with no accuracy loss (FER+ 83.0% to 83.7%, RAF-DB 67.2% to 67.4%).
- The exception is MobileNetV2 with per-tensor INT8: −1.98 points on FER+ and −3.60 on RAF-DB, caused by weight ranges that differ by up to 1,640× between channels and worst on soft, low-contrast images. A pre-registered recipe (equalise the weights, then fine-tune with the 8-bit rounding in the loop) removes it.
- Distillation adds about 1 point on FER+. Surprise, disgust and fear collapse on RAF-DB for every model, compressed or not.

**Where to start.** `report/export/report.pdf` (full report) or `report/report.md`; `PROJECT_COMPLETE_GUIDE.md` (beginner guide: every step, file, formula, command and likely questions); `DEMO_GUIDE.md` (live demos); `notes/` (reading notes and findings); `DECISIONS.md` (why each choice was made).

**Not in this repository:** the datasets (licences; see Data below), `runs/` (trained models and logits, about 3.5 GB) and logs. Without `data/` and `runs/` the training scripts and demos cannot run; the analysis scripts that read `results/*.csv` and `src/audit_numbers.py` do run.

## Environment
Tested on Windows 11, PowerShell, Python 3.11.4, an RTX 3050 Laptop GPU (4 GB, batch 128 fits) and an Intel i7-11800H CPU (latency). Exact package versions: `requirements.txt` (PyTorch 2.14.1 CUDA 13.0 build, ONNX Runtime 1.31.1).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install numpy pandas scikit-learn scipy matplotlib seaborn tqdm pillow opencv-python onnx onnxruntime fvcore pyyaml kaggle
```
Run everything from this folder (`p1-fer-compression`). ImageNet weights for ResNet-18 and MobileNetV2 are downloaded by torchvision on first use.

## Data (not included; follow each dataset's licence)
1. **FER2013** (`icml_face_data.csv`): Kaggle challenge *challenges-in-representation-learning-facial-expression-recognition-challenge*; accept the competition rules on the Kaggle site first. Place the CSV in `data/raw/`.
2. **FER+ labels**: `git clone https://github.com/microsoft/FERPlus data/raw/FERPlus` (file `fer2013new.csv`).
3. **RAF-DB** (basic subset, single label), Kaggle mirror `shuvoalok/raf-db-dataset`, into `data/raw/rafdb`. RAF-DB is for academic, non-commercial use only; do not redistribute; cite Li, Deng and Du (CVPR 2017).
Kaggle credentials are yours to provide (`KAGGLE_API_TOKEN`); none are stored in the repository.

```powershell
python src/prep_ferplus.py     # data/processed/ferplus_48.npz (majority vote, ties and non-7-class dropped; dup_in_train flag)
python src/prep_rafdb.py       # data/processed/rafdb_48.npz (label mapping in DECISIONS.md)
```

## Reproducing the results (approximate run times on the hardware above)
| Step | Command | Time | Produces |
|---|---|---|---|
| Sanity checks | `python src/train.py --selftest`, `--kdtest`; `python src/prune.py --selftest`; `python src/evaluate.py`; `python src/profiling.py` | minutes | all must PASS |
| Baselines (3 models × seeds 0–2) | `powershell -File run_baselines.ps1`; `python src/analysis.py baselines` | ~1 h | runs/*_base_s*, teacher choice, Table 1 |
| KD grid, finals | `powershell -File run_kd_grid.ps1`; `python src/analysis.py kd_grid`; `powershell -File run_kd_finals.ps1`; `python src/analysis.py kd_finals` | ~3 h + ~1 h | Table 2 |
| Pruning | `python src/prune.py --sensitivity`; `powershell -File run_prune_ft.ps1`; `powershell -File run_prune_more.ps1`; `python src/analysis.py prune_grid`; `python src/analysis.py prune_summary` | ~2 h | Fig. 2, Table 3 |
| INT8 | `powershell -File run_quant.ps1`; `python src/weight_range.py`; `python src/analysis.py quant_table` | ~1 h | Table 4, Fig. 3 |
| Final latencies (idle machine, plugged in, nothing else running) | `python src/latency_idle.py` | ~15 min | `results/latency_idle.csv` |
| Master table, analysis | `python src/analysis.py master`; `python src/analysis.py shift`; `python src/analysis.py pipelines`; `python src/calibration.py` | minutes | Tables 5–8 |
| Figures | `python src/figures.py` | minutes | Figs. 4–6 and pipeline diagram |
| Extra 1: schedule-matched scratch control | `powershell -File run_extra_scratch.ps1`; `python src/analysis.py extra_scratch` | ~1 h | Table 10 |
| Extra 2: decision margins | `python src/margin_analysis.py` | minutes | Table 11 |
| Extra 3: temperature from target labels (GPU) | `python src/temperature_target.py` | minutes | Table 12 |
| Extra 4: stress test (use the project `.venv` Python) | `python src/stress_test.py` | ~5 min | Table 13 |
| Extra 5: reverse direction (train on RAF-DB; use the project `.venv` Python) | `powershell -File run_reverse.ps1 -Phase base`, then `-Phase kd`, `prune`, `quant`; `python src/reverse_analysis.py` | ~1.5 h | Tables 14-15 |
| Extra 6: why INT8 hurts MobileNetV2 (project `.venv` Python) | `python src/equalize.py`; `powershell -File run_cle.ps1`; `powershell -File run_calib_domain.ps1`; `python src/quant_diagnosis.py`; `python src/input_props.py`; `python src/ext6_analysis.py` | ~1.5 h | Tables 16-19 |
| Extra 7: method (range-balanced, contrast-robust training; pre-registered in `notes/m6_preregistration.md`) | `powershell -File run_m6.ps1 -Phase B`, then `-Phase grid`, `-Phase main`, `-Phase control`; `python src/m6_analysis.py` | ~2 h | Tables 21-22 |
| Report | `python src/build_report.py` | seconds | `report/report.md` |
| Numbers audit | `python src/audit_numbers.py` | seconds | recomputes the headline numbers quoted in slides and prose from `results/*.csv`; must report 0 mismatches |
| Export (Word, PDF) | `pandoc -f markdown-blank_before_header report/report.md --resource-path=report -o report/export/report.docx` (PDF: build HTML with `pandoc -s --embed-resources`, then print with Edge/Chrome headless) | seconds | `report/export/` |

Every run is `python src/train.py ...` with a fixed seed; `config.json`, `metrics.json` and raw logits are saved in `runs/<name>/`. Seeds are 0, 1, 2 throughout. Selection of checkpoints, T/α, the pruning rule and the teacher uses FER+ validation only; test sets are never used for selection. Full command list, file map and code flow: `PROJECT_COMPLETE_GUIDE.md` (Sections 18 to 20); decisions and their reasons: `DECISIONS.md`.

## Layout
`src/` code · `runs/` one folder per trained model (not tracked) · `results/` tables, figures, CSVs · `notes/` reading notes, week findings, recipe · `report/` report source and build · `logs/` training logs (not tracked).

## Reproducibility notes
GPU TF32 rounding makes saved GPU logits differ from ONNX Runtime FP32 logits by about 1e-2 (accuracy ≤ 0.03 points); INT8 is compared with the ONNX FP32 version. Latency depends on the CPU and power plan; compare numbers only from the same machine.
