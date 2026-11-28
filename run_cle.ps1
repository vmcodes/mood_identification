# Extra 6a: INT8 of the equalised MobileNetV2 (src/equalize.py first) and of its ReLU control, per-tensor and per-channel, calibration seed = run seed.
# Run from p1-fer-compression with the project environment. Skips finished quantizations.
$py = ".venv\Scripts\python.exe"
foreach ($v in "relu", "eq") { foreach ($s in 0, 1, 2) {
  $r = "cle_mbv2_${v}_s$s"
  if (-not (Test-Path "runs\$r\int8_pt_minmax_n300_c$s\quant.json")) { & $py src/quantize.py --run $r --calib-seed $s --per-tensor *>> "logs\cle_quant.txt" }
  if (-not (Test-Path "runs\$r\int8_pc_minmax_n300_c$s\quant.json")) { & $py src/quantize.py --run $r --calib-seed $s *>> "logs\cle_quant.txt" }
} }
Write-Host "cle quant done"
