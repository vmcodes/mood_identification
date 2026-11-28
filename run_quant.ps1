# Day 7: INT8 PTQ (QDQ, MinMax, 300 training images) of every finalist, seeds 0-2. Per-channel everywhere; per-tensor for baselines and KD finals.
# Calibration subset = seed of the run (calib-seed). Skips configs already done. Run from p1-fer-compression.
$py = ".venv\Scripts\python.exe"
function Q($runs, $extra, $tagGran) {
  foreach ($r in $runs) {
    $s = $r.Substring($r.Length - 1)
    if (Test-Path "runs\$r\int8_${tagGran}_minmax_n300_c$s\quant.json") { continue }
    & $py src/quantize.py --run $r --calib-seed $s @extra *>> "logs\quant.txt"
  }
}
$base = foreach ($m in "resnet18", "mbv2", "mini_xception") { foreach ($s in 0, 1, 2) { "${m}_base_s$s" } }
$kd = foreach ($s in 0, 1, 2) { "mbv2_kd_T4_a0.7_s$s"; "mini_xception_kd_T2_a0.3_s$s" }
$pr = Get-ChildItem runs -Directory | Where-Object { $_.Name -match '^resnet18_p\d+(uniform|skip)(-random)?(_scratch)?_(ce|kd)_s\d$' } | ForEach-Object Name
Q ($base + $kd) @() "pc"
Q ($base + $kd) @("--per-tensor") "pt"
Q $pr @() "pc"
Write-Host "quant done"
