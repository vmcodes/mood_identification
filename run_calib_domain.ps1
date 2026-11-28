# Extra 6b: calibration-domain test. INT8 of MobileNetV2 (baseline and KD student, 3 seeds, per-tensor and per-channel) calibrated on the OTHER dataset's
# training images (300 images, MinMax, same calibration seed as the standard run). Forward models (trained on FER+) are calibrated on RAF-DB train images;
# reverse models (trained on RAF-DB, P1_DIRECTION=reverse for evaluation) on FER+ Training images. Output folders get the suffix _calraf / _calfer.
# Run from p1-fer-compression with the project environment. Skips finished quantizations.
$py = ".venv\Scripts\python.exe"
function Q($r, $src, $gran) {
  $s = $r.Substring($r.Length - 1)
  $tag = "int8_${gran}_minmax_n300_c${s}_cal${src}"
  if (Test-Path "runs\$r\$tag\quant.json") { return }
  $extra = @(); if ($gran -eq "pt") { $extra = @("--per-tensor") }
  & $py src/quantize.py --run $r --calib-seed $s --calib-source $src @extra *>> "logs\calib_domain.txt"
}
$env:P1_DIRECTION = ""
foreach ($m in "mbv2_base", "mbv2_kd_T4_a0.7") { foreach ($s in 0, 1, 2) { foreach ($g in "pt", "pc") { Q "${m}_s$s" "raf" $g } } }
$env:P1_DIRECTION = "reverse"
foreach ($m in "rev_mbv2_base", "rev_mbv2_kd_T4_a0.7") { foreach ($s in 0, 1, 2) { foreach ($g in "pt", "pc") { Q "${m}_s$s" "fer" $g } } }
Write-Host "calib domain done"
