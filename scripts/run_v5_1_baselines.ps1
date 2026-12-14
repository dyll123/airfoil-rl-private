param(
    [ValidateSet('check','smoke','evaluate','resume','summarize','all')]
    [string]$Mode = 'check',
    [string]$Python = 'python',
    [string]$Xfoil = '.\xfoil.exe',
    [string]$Protocol = '.\results_v5\protocol_v5_1\task_aware_protocol_v5_1.json',
    [string]$SourceGeneralization = '.\results_v5\generalization_v5_1',
    [string]$Output = '.\results_v5\baselines_v5_1_corrected',
    [int]$BootstrapResamples = 10000,
    [int]$BootstrapSeed = 20260912,
    [switch]$Offline,
    [switch]$ResumeExisting
)
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $ProjectRoot
try {
    if ($Offline -and $Mode -ne 'check') { throw '-Offline is valid only with -Mode check' }
    $CommonArguments = @(
        '.\scripts\evaluate_v5_1_baselines.py',
        '--protocol', $Protocol,
        '--source-generalization', $SourceGeneralization,
        '--xfoil', $Xfoil,
        '--output', $Output,
        '--bootstrap-resamples', $BootstrapResamples,
        '--bootstrap-seed', $BootstrapSeed
    )
    function Invoke-BaselineEvaluation {
        param([string]$Stage, [bool]$ResumeRun = $false)
        $StageArguments = $CommonArguments + @('--mode', $Stage)
        if ($Offline) { $StageArguments += '--offline' }
        if ($ResumeRun) { $StageArguments += '--resume' }
        & $Python @StageArguments
        if ($LASTEXITCODE -ne 0) { throw "V5.1 baseline $Stage failed (exit $LASTEXITCODE)" }
    }
    switch ($Mode) {
        'all' {
            Invoke-BaselineEvaluation -Stage 'check'
            Invoke-BaselineEvaluation -Stage 'smoke' -ResumeRun ([bool]$ResumeExisting)
            Invoke-BaselineEvaluation -Stage 'evaluate' -ResumeRun ([bool]$ResumeExisting)
        }
        'resume' { Invoke-BaselineEvaluation -Stage 'evaluate' -ResumeRun $true }
        default { Invoke-BaselineEvaluation -Stage $Mode -ResumeRun ([bool]$ResumeExisting) }
    }
}
finally { Pop-Location }
