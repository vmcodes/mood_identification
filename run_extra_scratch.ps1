# Extra 1 (user-approved after the freeze): schedule-matched scratch control for the 50% uniform architecture, KD (T=4, alpha=0.5), seeds 0-2.
#   scratch15: random init, 15 epochs (the fine-tuning schedule length), lr 1e-3, patience 8
#   ft40:      fine-tune from the l1-pruned teacher weights, 40 epochs (the scratch schedule length), lr 1e-4, patience 8
# Runs are named extra_* so they stay out of the headline master table. Skips finished runs. Run from p1-fer-compression.
$py = ".venv\Scripts\python.exe"
function Run($name, $argList) {
  if (Test-Path "runs\$name\metrics.json") { Write-Host "skip $name"; return }
  & $py src/train.py @argList --name $name --no-profile *> "logs\$name.txt"
  Write-Host "done $name"
}
foreach ($s in 0, 1, 2) {
  Run "extra_p50uniform_scratch15_kd_s$s" @("--model","resnet18","--prune-ratio",0.5,"--scratch","--method","kd","--T",4,"--alpha",0.5,"--lr","1e-3","--epochs",15,"--patience",8,"--seed",$s)
  Run "extra_p50uniform_ft40_kd_s$s" @("--model","resnet18","--prune-ratio",0.5,"--method","kd","--T",4,"--alpha",0.5,"--lr","1e-4","--epochs",40,"--patience",8,"--seed",$s)
}
Write-Host "extra scratch done"
