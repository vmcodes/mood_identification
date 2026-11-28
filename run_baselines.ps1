# Train the baselines: 3 models x seeds 0,1,2 (skips runs that already finished).
# Usage (from p1-fer-compression, venv not required): powershell -File run_baselines.ps1
$py = ".venv\Scripts\python.exe"
foreach ($model in "resnet18", "mbv2", "mini_xception") {
    foreach ($seed in 0, 1, 2) {
        $name = if ($model -eq "mini_xception") { "mini_xception_base_s$seed" } else { "${model}_base_s$seed" }
        if (Test-Path "runs/$name/metrics.json") { Write-Host "skip $name (done)"; continue }
        Write-Host "=== $name ==="
        & $py -W ignore src/train.py --model $model --seed $seed --name $name 2>&1 | Select-String "run |early|best val|acc "
    }
}
Write-Host "ALL BASELINES DONE"
