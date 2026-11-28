# Day 6 (user-approved): seeds 1 and 2 for all 8 pruned configs, plus the two Paper 3 controls at 50% uniform with KD fine-tuning, seeds 0-2.
#   random: filters chosen at random instead of by l1 (same fine-tune recipe)
#   scratch: same pruned architecture, random init, lr 1e-3, 40 epochs, patience 8 (a fair recipe for training from scratch)
# Skips runs that already have metrics.json. Run from p1-fer-compression.
$py = ".venv\Scripts\python.exe"
function Run($name, $argList) {
  if (Test-Path "runs\$name\metrics.json") { Write-Host "skip $name"; return }
  & $py src/train.py @argList *> "logs\$name.txt"
  Write-Host "done $name"
}
foreach ($s in 1, 2) {
  foreach ($r in 0.3, 0.5, 0.7) { foreach ($ft in "ce", "kd") {
    Run "resnet18_p$([int]($r*100))uniform_${ft}_s$s" @("--model","resnet18","--prune-ratio",$r,"--prune-rule","uniform","--method",$ft,"--T",4,"--alpha",0.5,"--lr","1e-4","--epochs",15,"--patience",5,"--seed",$s)
  } }
  foreach ($ft in "ce", "kd") {
    Run "resnet18_p50skip_${ft}_s$s" @("--model","resnet18","--prune-ratio",0.5,"--prune-rule","skip","--method",$ft,"--T",4,"--alpha",0.5,"--lr","1e-4","--epochs",15,"--patience",5,"--seed",$s)
  }
}
foreach ($s in 0, 1, 2) {
  Run "resnet18_p50uniform-random_kd_s$s" @("--model","resnet18","--prune-ratio",0.5,"--prune-mode","random","--method","kd","--T",4,"--alpha",0.5,"--lr","1e-4","--epochs",15,"--patience",5,"--seed",$s)
}
foreach ($s in 0, 1, 2) {
  Run "resnet18_p50uniform_scratch_kd_s$s" @("--model","resnet18","--prune-ratio",0.5,"--scratch","--method","kd","--T",4,"--alpha",0.5,"--lr","1e-3","--epochs",40,"--patience",8,"--seed",$s)
}
