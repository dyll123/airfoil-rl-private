param(
    [ValidateSet('check','smoke','evaluate','resume','summarize','all')]
    [string]$Mode = 'check',
    [string]$Python = 'python',
    [string]$Xfoil = '.\xfoil.exe',
    [string]$TrainingRoot = '.\results_v5\training_v5_1',
    [string]$ModelsRoot = '.\models_v5\training_v5_1',
    [string]$Output = '.\results_v5\generalization_v5_1',
    [switch]$Offline,
    [switch]$ResumeExisting
)
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $ProjectRoot
try {
    if ($Offline -and $Mode -ne 'check') { throw '-Offline is valid only with -Mode check' }
    $CommonArguments = @(
        '.\scripts\evaluate_v5_1_generalization.py',
        '--training-root', $TrainingRoot, '--models-root', $ModelsRoot,
        '--xfoil', $Xfoil, '--output', $Output
    )
    function Invoke-Evaluation {
        param([string]$Stage, [bool]$ResumeRun = $false)
        $StageArguments = $CommonArguments + @('--mode', $Stage)
        if ($Offline) { $StageArguments += '--offline' }
        if ($ResumeRun) { $StageArguments += '--resume' }
        & $Python @StageArguments
        if ($LASTEXITCODE -ne 0) { throw "V5.1 $Stage failed (exit $LASTEXITCODE)" }
    }
    switch ($Mode) {
        'all' {
            Invoke-Evaluation -Stage 'check'
            Invoke-Evaluation -Stage 'smoke' -ResumeRun ([bool]$ResumeExisting)
            Invoke-Evaluation -Stage 'evaluate' -ResumeRun ([bool]$ResumeExisting)
        }
        'resume' { Invoke-Evaluation -Stage 'evaluate' -ResumeRun $true }
        default { Invoke-Evaluation -Stage $Mode -ResumeRun ([bool]$ResumeExisting) }
    }
}
finally { Pop-Location }
