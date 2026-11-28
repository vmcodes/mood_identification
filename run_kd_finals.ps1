# KD finals (plan S3.6): best (T, alpha) per student chosen on validation (results/kd_best.txt), seeds 0,1,2.
# Seed 0 is the grid run itself; finished runs are skipped. Run from p1-fer-compression.
$py = ".venv\Scripts\python.exe"
$finals = @(@("mini_xception", 2, 0.3), @("mbv2", 4, 0.7))
foreach ($f in $finals) {
  $m, $T, $a = $f
  foreach ($s in 0, 1, 2) {
    $name = "${m}_kd_T${T}_a${a}_s${s}"
    if (Test-Path "runs\$name\metrics.json") { Write-Host "skip $name"; continue }
    & $py src/train.py --model $m --method kd --T $T --alpha $a --seed $s *> "logs\$name.txt"
    Write-Host "done $name"
  }
}
