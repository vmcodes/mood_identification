# Extra 7 (method): range-balanced, contrast-robust training for per-tensor INT8. Pre-registered in notes/m6_preregistration.md.
# Usage (from p1-fer-compression, project environment), phases in this order:
#   powershell -File run_m6.ps1 -Phase B       train Part B (wide augmentation) MobileNetV2, seeds 0-2 -> runs/m6_B_s*
#   powershell -File run_m6.ps1 -Phase grid    choose the fine-tune learning rate on validation (seed 0, variant A)
#   powershell -File run_m6.ps1 -Phase main    Part A (from the standard baselines) and A+B (from the Part B models), seeds 0-2, with real INT8
param([string]$Phase = "B")
$py = ".venv\Scripts\python.exe"
if ($Phase -eq "B") {
  $env:P1_AUG = "wide"
  foreach ($s in 0, 1, 2) {
    $n = "m6_B_s$s"
    if (-not (Test-Path "runs\$n\metrics.json")) { & $py src/train.py --model mbv2 --seed $s --name $n *> "logs\$n.txt" }
    Write-Host "done $n"
  }
}
if ($Phase -eq "grid") { & $py src/robust_int8.py grid *> "logs\m6_grid.txt" }
if ($Phase -eq "control") {                      # post-hoc control (not pre-registered): equalise + the same fine-tune without weight rounding
  $lr = (Get-Content "results\m6_lr.txt").Trim()
  foreach ($s in 0, 1, 2) {
    $n = "m6_A0_s$s"
    if (-not (Test-Path "runs\$n\int8_pc_minmax_n300_c$s\quant.json")) { & $py src/robust_int8.py run --variant A0 --seed $s --lr $lr *> "logs\$n.txt" }
    Write-Host "done $n"
  }
}
if ($Phase -eq "main") {
  $lr = (Get-Content "results\m6_lr.txt").Trim()
  foreach ($s in 0, 1, 2) {                      # Part B models: standard INT8 recipe (per-tensor and per-channel), no further training
    $n = "m6_B_s$s"
    if (-not (Test-Path "runs\$n\int8_pt_minmax_n300_c$s\quant.json")) { & $py src/quantize.py --run $n --calib-seed $s --per-tensor *>> "logs\m6_B_quant.txt" }
    if (-not (Test-Path "runs\$n\int8_pc_minmax_n300_c$s\quant.json")) { & $py src/quantize.py --run $n --calib-seed $s *>> "logs\m6_B_quant.txt" }
  }
  foreach ($v in "A", "AB") { foreach ($s in 0, 1, 2) {
    $n = "m6_${v}_s$s"
    if (-not (Test-Path "runs\$n\int8_pc_minmax_n300_c$s\quant.json")) { & $py src/robust_int8.py run --variant $v --seed $s --lr $lr *> "logs\$n.txt" }
    Write-Host "done $n"
  } }
}
