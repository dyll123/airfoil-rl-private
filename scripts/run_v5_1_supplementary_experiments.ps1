param(
    [ValidateSet('all','check','cold','polars','summarize')]
    [string]$Mode = 'all',
    [string]$Python = 'python',
    [string]$Xfoil = '.\xfoil.exe',
    [string]$ModelsRoot = '.\models_v5\training_v5_1',
    [string]$TrainingRoot = '.\results_v5\training_v5_1',
    [string]$Source = '.\results_v5\generalization_v5_1',
    [string]$Baselines = '.\results_v5\baselines_v5_1_corrected',
    [string]$Inputs = '.\experiment_inputs\v5_1_supplementary_20260914',
    [string]$Output = '.\results_v5\supplementary_experiments_v5_1'
)
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $ProjectRoot
try {
    function Invoke-Checked {
        param([string[]]$Arguments)
        & $Python @Arguments
        if ($LASTEXITCODE -ne 0) { throw "Experiment command failed (exit $LASTEXITCODE). Existing committed records are retained for resume." }
    }
    $ColdArguments = @('scripts/evaluate_v5_1_cold_start.py', '--models-root', $ModelsRoot,
        '--training-root', $TrainingRoot, '--source', $Source, '--baselines', $Baselines,
        '--xfoil', $Xfoil, '--output', (Join-Path $Output 'cold_start'))
    $PolarArguments = @('scripts/evaluate_v5_1_representative_polars.py',
        '--cases', (Join-Path $Inputs 'representative_cases.json'),
        '--source-manifest', (Join-Path $Inputs 'generalization_manifest.json'),
        '--xfoil', $Xfoil, '--output', (Join-Path $Output 'polars'))

    if ($Mode -in @('all','check','cold')) {
        Invoke-Checked -Arguments ($ColdArguments + @('--mode','check'))
    }
    if ($Mode -in @('all','check','polars')) {
        Invoke-Checked -Arguments ($PolarArguments + @('--mode','check'))
    }
    if ($Mode -in @('all','cold')) {
        Invoke-Checked -Arguments ($ColdArguments + @('--mode','smoke'))
        Invoke-Checked -Arguments ($ColdArguments + @('--mode','evaluate'))
    }
    if ($Mode -in @('all','polars')) {
        Invoke-Checked -Arguments ($PolarArguments + @('--mode','run'))
    }
    if ($Mode -eq 'summarize') {
        Invoke-Checked -Arguments ($ColdArguments + @('--mode','summarize'))
        Invoke-Checked -Arguments ($PolarArguments + @('--mode','summarize'))
    }
    Write-Host "Outputs: $Output"
    Write-Host 'Repeat the same command to resume; completed records are verified and skipped.'
}
finally { Pop-Location }
