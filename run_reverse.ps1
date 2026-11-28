# Extra 5: reverse direction. Train on RAF-DB (90% of its train split), validate on the other 10% (fixed), test on RAF-DB test (same dataset)
# and FER+ PrivateTest (unseen). Runs are named rev_*; P1_DIRECTION=reverse switches data.py. Seeds 0,1,2. Finished runs are skipped.
# Usage: powershell -File run_reverse.ps1 -Phase base|kd|prune|quant     (run from p1-fer-compression, phases in this order)
param([string]$Phase = "base")
$py = ".venv\Scripts\python.exe"
$env:P1_DIRECTION = "reverse"
function Run($name, $argList) {
  if (Test-Path "runs\$name\metrics.json") { Write-Host "skip $name"; return }
  & $py src/train.py @argList --name $name *> "logs\$name.txt"
  Write-Host "done $name"
}
if ($Phase -eq "base") {
  foreach ($m in "resnet18", "mbv2", "mini_xception") { foreach ($s in 0, 1, 2) { Run "rev_${m}_base_s$s" @("--model", $m, "--seed", $s) } }
  # teacher = ResNet-18 seed with the best RAF-DB validation accuracy (validation only)
  $best = 0; $bn = ""
  foreach ($s in 0, 1, 2) { $v = (Get-Content "runs\rev_resnet18_base_s$s\metrics.json" | ConvertFrom-Json).val.full.accuracy; if ($v -gt $best) { $best = $v; $bn = "rev_resnet18_base_s$s" } }
  Set-Content "results\rev_teacher.txt" $bn; Write-Host "teacher $bn (val $best)"
}
if ($Phase -eq "kd") {
  $teacher = (Get-Content "results\rev_teacher.txt").Trim()
  # (T, alpha) reused from the forward direction (chosen there on FER+ validation); not re-tuned
  foreach ($f in @(@("mini_xception", 2, 0.3), @("mbv2", 4, 0.7))) {
    $m, $T, $a = $f
    foreach ($s in 0, 1, 2) { Run "rev_${m}_kd_T${T}_a${a}_s$s" @("--model", $m, "--method", "kd", "--T", $T, "--alpha", $a, "--seed", $s, "--teacher", $teacher) }
  }
}
if ($Phase -eq "prune") {
  $teacher = (Get-Content "results\rev_teacher.txt").Trim()
  foreach ($rule in "skip", "uniform") { foreach ($s in 0, 1, 2) {
    Run "rev_resnet18_p50${rule}_kd_s$s" @("--model", "resnet18", "--prune-ratio", 0.5, "--prune-rule", $rule, "--method", "kd", "--T", 4, "--alpha", 0.5, "--lr", "1e-4", "--epochs", 15, "--patience", 5, "--seed", $s, "--teacher", $teacher) } }
}
if ($Phase -eq "quant") {
  $runs = Get-ChildItem runs -Directory | Where-Object { $_.Name -match '^rev_.*_s\d$' } | ForEach-Object Name
  foreach ($r in $runs) {
    $s = $r.Substring($r.Length - 1)
    if (-not (Test-Path "runs\$r\int8_pc_minmax_n300_c$s\quant.json")) { & $py src/quantize.py --run $r --calib-seed $s *>> "logs\rev_quant.txt" }
    if ($r -match '_base_|_kd_T' -and -not (Test-Path "runs\$r\int8_pt_minmax_n300_c$s\quant.json")) { & $py src/quantize.py --run $r --calib-seed $s --per-tensor *>> "logs\rev_quant.txt" }
  }
  Write-Host "quant done"
}
