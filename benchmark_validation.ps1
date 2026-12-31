# Run only after training has finished. Uses original-resolution validation masks.
param(
    [string[]]$RunNames = @(
        "unet_lite_v2",
        "unet_wide_v2",
        "unet_resnet18_scratch",
        "unet_resnet18_pretrained",
        "unet_lite_512",
        "unet_resnet18_pretrained_512",
        "unet_plusplus_v3",
        "attention_unet_v3",
        "transunet_v3"
    ),
    [string]$Output = ".\results\validation_v3"
)
$ErrorActionPreference = "Stop"
if (-not (Test-Path ".\src\validate.py")) { throw "Run this script from the repository root." }
$reports = @()
foreach ($r in $RunNames) {
    $checkpoint = ".\runs\$r\best_model.pt"
    if (-not (Test-Path $checkpoint)) {
        Write-Warning "Missing checkpoint: $checkpoint. Skipping."
        continue
    }
    $destination = Join-Path $Output $r
    uv run --no-sync .\src\validate.py --checkpoint $checkpoint --images .\dataset\valid --masks .\dataset\valid\masks --out $destination --split valid --samples 5 --seed 42 --threshold 0.5
    if ($LASTEXITCODE -ne 0) { throw "Validation failed: $r" }
    $reports += (Join-Path $destination "metrics.json")
}
if ($reports.Count -lt 2) { throw "At least two successful validation reports are required." }
uv run --no-sync .\src\compare.py @reports --out (Join-Path $Output "benchmark")
if ($LASTEXITCODE -ne 0) { throw "Comparison failed." }
Write-Host "Benchmark saved to $Output\benchmark."
