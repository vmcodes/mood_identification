# KD grid (plan S3.4): 2 students x T in {1,2,4,8} x alpha in {0.3,0.5,0.7}, seed 0, teacher = results/teacher.txt.
# Skips runs that already have metrics.json. Run from p1-fer-compression with: powershell -File run_kd_grid.ps1
$py = ".venv\Scripts\python.exe"
foreach ($m in "mini_xception", "mbv2") {
  foreach ($T in 1, 2, 4, 8) {
    foreach ($a in 0.3, 0.5, 0.7) {
      $name = "${m}_kd_T${T}_a${a}_s0"
      if (Test-Path "runs\$name\metrics.json") { Write-Host "skip $name"; continue }
      & $py src/train.py --model $m --method kd --T $T --alpha $a --seed 0 *> "logs\$name.txt"
      Write-Host "done $name"
    }
  }
}
