param(
    [ValidateSet('prepare','check','llm-smoke','llm-run','llm-summary','ppo-check','ppo-smoke','ppo-run','ppo-summary')]
    [string]$Mode = 'check',
    [string]$Python = 'python',
    [string]$Output = 'results_v5/llm_screening_v5_1',
    [string]$ModelsRoot = 'models_v5/training_v5_1',
    [string]$TrainingRoot = 'results_v5/training_v5_1',
    [string]$Xfoil = 'xfoil.exe',
    [switch]$ResumeExisting,
    [switch]$Offline
)
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    if ($Mode.StartsWith('ppo-')) {
        $Stage = $Mode.Substring(4)
        if ($Stage -eq 'summary') { $Stage = 'summarize' }
        $RunArguments = @('scripts/evaluate_v5_1_llm_screening.py', '--mode', $Stage,
            '--screening-root', $Output, '--output', ($Output + '_ppo'),
            '--models-root', $ModelsRoot, '--training-root', $TrainingRoot, '--xfoil', $Xfoil)
        if ($Offline) { $RunArguments += '--offline' }
    }
    else {
        if ($Offline) { throw '-Offline is only used with -Mode ppo-check; check/prepare never call the API.' }
        $Stage = $Mode -replace '^llm-', ''
        if ($Stage -eq 'summary') { $Stage = 'summarize' }
        $RunArguments = @('scripts/run_v5_1_llm_screening.py', '--mode', $Stage, '--output', $Output)
    }
    if ($ResumeExisting) { $RunArguments += '--resume' }
    & $Python @RunArguments
    if ($LASTEXITCODE -ne 0) { throw "LLM screening stage failed: $Mode (exit $LASTEXITCODE)" }
}
finally { Pop-Location }
