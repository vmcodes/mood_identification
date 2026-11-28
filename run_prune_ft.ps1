# Day 6 pruning fine-tunes (plan S4.6): ResNet-18 pruned from the teacher (results/teacher.txt), fine-tuned 15 epochs at lr 1e-4,
# early stop on validation (patience 5). CE = hard labels; KD = distillation from the unpruned teacher (T=4, alpha=0.5).
# Usage: powershell -File run_prune_ft.ps1            (main grid, seed 0)
# Skips runs that already have metrics.json.
$py = ".venv\Scripts\python.exe"
$jobs = @()
foreach ($r in 0.3, 0.5, 0.7) { foreach ($ft in "ce", "kd") { $jobs += ,@($r, "uniform", $ft) } }
foreach ($ft in "ce", "kd") { $jobs += ,@(0.5, "skip", $ft) }
foreach ($j in $jobs) {
  $r, $rule, $ft = $j
  $name = "resnet18_p$([int]($r*100))${rule}_${ft}_s0"
  if (Test-Path "runs\$name\metrics.json") { Write-Host "skip $name"; continue }
  & $py src/train.py --model resnet18 --prune-ratio $r --prune-rule $rule --method $ft --T 4 --alpha 0.5 --lr 1e-4 --epochs 15 --patience 5 --seed 0 *> "logs\$name.txt"
  Write-Host "done $name"
}
