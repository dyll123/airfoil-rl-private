param(
    [ValidateSet('all','check','smoke','evaluate','resume','summarize')][string]$Mode='check',
    [string]$Python='python',
    [string]$Xfoil='.\xfoil.exe',
    [string]$SourceGeneralization='.\results_v5\generalization_v5_1',
    [string]$SourceBaselines='.\results_v5\baselines_v5_1',
    [string]$Output='.\results_v5\baselines_v5_1_corrected',
    [switch]$Offline,
    [switch]$ResumeExisting
)
$ErrorActionPreference='Stop'
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    if ($Offline -and $Mode -ne 'check') { throw '-Offline is check-only' }
    $Common=@('.\scripts\repair_v5_1_cobyla.py','--xfoil',$Xfoil,'--source-generalization',$SourceGeneralization,'--source-baselines',$SourceBaselines,'--output',$Output)
    function Invoke-Repair([string]$Stage,[bool]$ResumeRun=$false) {
        $StageArgs=$Common+@('--mode',$Stage)
        if($Offline){$StageArgs+='--offline'}
        if($ResumeRun){$StageArgs+='--resume'}
        & $Python @StageArgs
        if($LASTEXITCODE -ne 0){throw "Repair $Stage failed: $LASTEXITCODE"}
    }
    switch($Mode){
        'all' { Invoke-Repair 'check'; Invoke-Repair 'smoke' ([bool]$ResumeExisting); Invoke-Repair 'evaluate' ([bool]$ResumeExisting) }
        'resume' { Invoke-Repair 'evaluate' $true }
        default { Invoke-Repair $Mode ([bool]$ResumeExisting) }
    }
} finally { Pop-Location }
