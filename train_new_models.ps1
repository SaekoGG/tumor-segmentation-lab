# Run from the repository root, after all current GPU training has finished.
# Existing checkpoints are protected by train.py; use a new run suffix if needed.
param(
    [ValidateRange(1,1000)][int]$Epochs = 50,
    [ValidateRange(1,128)][int]$BatchSize = 8,
    [ValidateRange(64,2048)][int]$ImageSize = 256,
    [string]$Suffix = "v3"
)
$ErrorActionPreference = "Stop"
if (-not (Test-Path ".\src\train.py")) { throw "Run this script from the repository root." }
if ($ImageSize % 32 -ne 0) { throw "ImageSize must be divisible by 32." }
$models = @(
    @{Name="unet_plusplus_$Suffix"; Model="unet-plusplus"},
    @{Name="attention_unet_$Suffix"; Model="attention-unet"},
    @{Name="transunet_$Suffix"; Model="transunet"}
)
foreach ($m in $models) {
    $runDir = ".\runs\$($m.Name)"
    if ((Test-Path "$runDir\best_model.pt") -or (Test-Path "$runDir\last_model.pt") -or (Test-Path "$runDir\history.csv")) {
        Write-Warning "Skipping existing run $($m.Name). Review it before benchmarking; it may be incomplete."
        continue
    }
    $trainArgs = @(
        "--train-images", ".\dataset\train",
        "--train-masks", ".\dataset\train\masks",
        "--val-images", ".\dataset\valid",
        "--val-masks", ".\dataset\valid\masks",
        "--out", $runDir,
        "--model", $m.Model,
        "--epochs", "$Epochs",
        "--batch-size", "$BatchSize",
        "--image-size", "$ImageSize",
        "--seed", "42",
        "--preview-every", "5"
    )
    Write-Host "Training $($m.Name)"
    uv run --no-sync .\src\train.py @trainArgs
    if ($LASTEXITCODE -ne 0) { throw "Training failed: $($m.Name). Review the error before restarting." }
}
Write-Host "Training sequence finished."
