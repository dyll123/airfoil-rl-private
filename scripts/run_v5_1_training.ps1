param(
    [ValidateSet("check", "train", "all")]
    [string]$Mode = "all",
    [int[]]$Seeds = @(0, 1, 2),
    [int]$FormalTimesteps = 150000,
    [string]$Python = "python",
    [string]$Xfoil = ".\xfoil.exe",
    [string]$Protocol = ".\results_v5\protocol_v5_1\task_aware_protocol_v5_1.json",
    [string]$ResultsRoot = ".\results_v5\training_v5_1",
    [string]$ModelsRoot = ".\models_v5\training_v5_1"
)

$ErrorActionPreference = "Stop"
$LauncherVersion = "task-aware-v5.1-retrieval-local-training-v1"
Write-Host "Training launcher: $LauncherVersion"
Write-Host "Python: $Python"
Write-Host "Protocol: $Protocol"

if ($FormalTimesteps -le 0) {
    throw "FormalTimesteps must be positive"
}
if (-not (Test-Path -LiteralPath $Protocol -PathType Leaf)) {
    throw "Protocol not found: $Protocol"
}
if ($Mode -in @("train", "all")) {
    if (-not (Test-Path -LiteralPath $Xfoil -PathType Leaf)) {
        throw "XFOIL executable not found: $Xfoil"
    }
    $env:XFOIL_PATH = (Resolve-Path -LiteralPath $Xfoil).Path
    Write-Host "XFOIL: $env:XFOIL_PATH"
}

function Invoke-CheckedPython {
    param(
        [string]$Description,
        [string[]]$Arguments
    )
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Description failed with exit code $LASTEXITCODE"
    }
}

if ($Mode -in @("check", "all")) {
    Invoke-CheckedPython -Description "V5.1 setup check" -Arguments @(
        ".\scripts\check_v5_1_training_setup.py",
        "--protocol", $Protocol
    )
}

if ($Mode -in @("train", "all")) {
    foreach ($Seed in $Seeds) {
        $RunName = "retrieval-local-film-ppo__seed$Seed"
        Write-Host "Starting $RunName"
        Invoke-CheckedPython -Description "V5.1 training seed $Seed" -Arguments @(
            ".\train_rl.py",
            "--seed", "$Seed",
            "--run-name", $RunName,
            "--total-timesteps", "$FormalTimesteps",
            "--results-root", $ResultsRoot,
            "--models-root", $ModelsRoot,
            "--condition-protocol-file", $Protocol,
            "--warm-start-ranking-mode", "q-aligned",
            "--warm-start-top-k", "5",
            "--warm-start-min-tier", "3",
            "--policy-architecture", "film",
            "--reward-mode", "weighted-sum"
        )
    }
}

Write-Host "V5.1 launcher completed."
