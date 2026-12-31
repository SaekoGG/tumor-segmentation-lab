# Run from the repository root, after other GPU training has finished.
# All variants share the original ResNet18 ImageNet protocol (seed 42).
[CmdletBinding()]
param(
    [switch]$ValidateOnly,
    [switch]$TrainOnly
)
$ErrorActionPreference = 'Stop'
if ($ValidateOnly -and $TrainOnly) { throw 'Choose only one mode.' }
if (-not (Test-Path '.\src\optimizers.py')) { throw 'Install the optimizer update into the repository first.' }
$experiments = @(
    @{Name='resnet18_opt_adam_l2'; Optimizer='adam'; WeightDecay='0.0001'},
    @{Name='resnet18_opt_adamw'; Optimizer='adamw'; WeightDecay='0.0001'},
    @{Name='resnet18_opt_amsgrad'; Optimizer='amsgrad'; WeightDecay='0'},
    @{Name='resnet18_opt_radam'; Optimizer='radam'; WeightDecay='0'},
    @{Name='resnet18_opt_nadam'; Optimizer='nadam'; WeightDecay='0'},
    @{Name='resnet18_opt_adamax'; Optimizer='adamax'; WeightDecay='0'}
)

# The already trained Adam baseline must have the same protocol.
$baseline = '.\runs\unet_resnet18_pretrained'
if (-not (Test-Path "$baseline\best_model.pt")) {
    throw 'Existing Adam baseline not found: runs\unet_resnet18_pretrained.'
}
$config = Get-Content "$baseline\config.json" -Raw | ConvertFrom-Json
if ($config.model_name -ne 'unet-resnet18' -or
    -not $config.pretrained -or $config.seed -ne 42 -or
    $config.image_size -ne 256 -or $config.batch_size -ne 8 -or
    $config.lr -ne 0.001 -or $config.dropout -ne 0.15 -or
    $config.normalization_mode -ne 'standard' -or -not $config.augment -or
    $config.flip -or $config.patience -ne 10 -or
    $config.epochs_requested -ne 50 -or -not $config.amp -or
    ($config.optimizer -and $config.optimizer -ne 'adam') -or
    ($config.weight_decay -and $config.weight_decay -ne 0)) {
    throw 'Baseline protocol does not match the fixed optimizer comparison.'
}

# Check the same completion rules as train.py: max epochs or ten stale epochs.
function Test-CompletedRun([string]$Path) {
    if (-not (Test-Path "$Path\best_model.pt") -or -not (Test-Path "$Path\history.csv")) { return $false }
    $history = @(Import-Csv "$Path\history.csv")
    if ($history.Count -eq 0) { return $false }
    $best = -1.0
    $bestEpoch = 0
    foreach ($row in $history) {
        $dice = [double]::Parse($row.val_dice, [Globalization.CultureInfo]::InvariantCulture)
        if ($dice -gt $best) { $best = $dice; $bestEpoch = [int]$row.epoch }
    }
    $last = [int]$history[-1].epoch
    return ($last -ge 50 -or ($last - $bestEpoch) -ge 10)
}

if (-not $ValidateOnly) {
    foreach ($e in $experiments) {
        $run = ".\runs\$($e.Name)"
        if (Test-CompletedRun $run) {
            Write-Host "Skipping completed run $($e.Name)."
            continue
        }
        $resumeArgs = @()
        if ((Test-Path "$run\best_model.pt") -and (Test-Path "$run\last_model.pt")) {
            $resumeArgs = @('--resume', "$run\last_model.pt")
        }
        elseif ((Test-Path "$run\best_model.pt") -or (Test-Path "$run\last_model.pt") -or (Test-Path "$run\history.csv")) {
            throw "Incomplete run state in $run. Back it up and inspect it before continuing."
        }
        uv run --no-sync .\src\train.py --train-images .\dataset\train --train-masks .\dataset\train\masks --val-images .\dataset\valid --val-masks .\dataset\valid\masks --out $run --model unet-resnet18 --pretrained --epochs 50 --batch-size 8 --image-size 256 --seed 42 --lr 0.001 --dropout 0.15 --optimizer $e.Optimizer --weight-decay $e.WeightDecay --preview-every 5 @resumeArgs
        if ($LASTEXITCODE -ne 0) { throw "Training failed: $($e.Name)" }
    }
}
if ($TrainOnly) { return }
$reports = @()
$names = @('unet_resnet18_pretrained') + @($experiments | ForEach-Object { $_.Name })
# Require every result before producing the benchmark.
foreach ($name in $names) {
    if (-not (Test-CompletedRun ".\runs\$name")) { throw "Run is missing or incomplete: $name" }
}
foreach ($name in $names) {
    $out = ".\results\optimizer_validation\$name"
    uv run --no-sync .\src\validate.py --checkpoint ".\runs\$name\best_model.pt" --images .\dataset\valid --masks .\dataset\valid\masks --out $out --split valid --samples 5 --seed 42 --threshold 0.5
    if ($LASTEXITCODE -ne 0) { throw "Validation failed: $name" }
    $reports += Join-Path $out 'metrics.json'
}
uv run --no-sync .\src\compare.py @reports --out .\results\optimizer_validation\benchmark
if ($LASTEXITCODE -ne 0) { throw 'Optimizer comparison failed.' }
Write-Host 'Optimizer benchmark finished: results\optimizer_validation\benchmark'
