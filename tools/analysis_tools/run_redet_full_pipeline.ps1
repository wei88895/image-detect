param(
    [string]$PythonExe = 'C:\Users\26021\miniconda3\envs\quant\python.exe',
    [string]$ConfigPath = 'configs/redet/redet_decouple_kdre_probe1.py',
    [int]$OutputIndex = 5,
    [int]$Seed = 0,
    [string]$ExistingWorkDir = '',
    [string]$ExperimentName = '',
    [int]$WaitProcessId = 0,
    [switch]$SkipTrain,
    [switch]$SkipBenchmark
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $RepoRoot
$Timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
if ([string]::IsNullOrWhiteSpace($ExperimentName)) {
    if (-not [string]::IsNullOrWhiteSpace($ExistingWorkDir)) {
        $ExperimentName = Split-Path -Leaf $ExistingWorkDir
    }
    else {
        $ExperimentName = "redet_decouple_kdre_probe1_retry_$Timestamp"
    }
}

if ([string]::IsNullOrWhiteSpace($ExistingWorkDir)) {
    $WorkDir = Join-Path $RepoRoot "work_dirs\$ExperimentName"
}
else {
    if ([System.IO.Path]::IsPathRooted($ExistingWorkDir)) {
        $WorkDir = $ExistingWorkDir
    }
    else {
        $WorkDir = Join-Path $RepoRoot $ExistingWorkDir
    }
}

$OutputRoot = Join-Path $RepoRoot "output_$OutputIndex"
$OutputDir = Join-Path $OutputRoot $ExperimentName
$SummaryRoot = Join-Path $OutputRoot 'summary_all'
$PipelineLog = Join-Path $WorkDir 'pipeline_live.log'
$PipelineStatus = Join-Path $WorkDir 'pipeline_status.json'

New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null
New-Item -ItemType Directory -Force -Path $OutputRoot | Out-Null
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

function Write-Status {
    param(
        [string]$Stage,
        [string]$State,
        [string]$Message = ''
    )
    $payload = [ordered]@{
        experiment_name = $ExperimentName
        stage = $Stage
        state = $State
        message = $Message
        work_dir = $WorkDir
        output_root = $OutputRoot
        output_dir = $OutputDir
        pipeline_log = $PipelineLog
        updated_at = (Get-Date).ToString('s')
    }
    $payload | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 $PipelineStatus
}

function Invoke-And-Tee {
    param(
        [string]$Stage,
        [string[]]$Arguments
    )
    Write-Status -Stage $Stage -State 'running' -Message ($Arguments -join ' ')
    & $PythonExe @Arguments 2>&1 | Tee-Object -FilePath $PipelineLog -Append
    if ($LASTEXITCODE -ne 0) {
        Write-Status -Stage $Stage -State 'failed' -Message "exit_code=$LASTEXITCODE"
        throw "Stage '$Stage' failed with exit code $LASTEXITCODE"
    }
    Write-Status -Stage $Stage -State 'completed'
}

function Copy-IfExists {
    param(
        [string]$Source,
        [string]$Destination
    )
    if (Test-Path $Source) {
        Copy-Item -Recurse -Force $Source $Destination
    }
}

function Get-LatestScalarMessage {
    $scalarPath = Join-Path $WorkDir '*\vis_data\scalars.json'
    $latestScalar = Get-ChildItem -Path $scalarPath -File -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime |
        Select-Object -Last 1
    if ($null -eq $latestScalar) {
        return ''
    }

    $lastLine = Get-Content $latestScalar.FullName -Tail 1 -ErrorAction SilentlyContinue
    if ([string]::IsNullOrWhiteSpace($lastLine)) {
        return ''
    }

    try {
        $record = $lastLine | ConvertFrom-Json
        return "waiting for pid=$WaitProcessId epoch=$($record.epoch) iter=$($record.iter) loss=$([double]$record.loss) lr=$([double]$record.lr)"
    }
    catch {
        return "waiting for pid=$WaitProcessId"
    }
}

Write-Status -Stage 'init' -State 'running' -Message 'pipeline bootstrapped'

if (-not $SkipTrain) {
    $TrainArgs = @(
        'tools/train.py',
        $ConfigPath,
        '--work-dir',
        $WorkDir,
        '--seed',
        "$Seed",
        '--cfg-options',
        "experiment_name=$ExperimentName",
        "experiment_meta.experiment_name=$ExperimentName",
        "experiment_meta.method_name=$ExperimentName"
    )

    Invoke-And-Tee -Stage 'train' -Arguments $TrainArgs
}
else {
    if ($WaitProcessId -gt 0) {
        while ($null -ne (Get-Process -Id $WaitProcessId -ErrorAction SilentlyContinue)) {
            $waitMessage = Get-LatestScalarMessage
            if ([string]::IsNullOrWhiteSpace($waitMessage)) {
                $waitMessage = "waiting for pid=$WaitProcessId"
            }
            Write-Status -Stage 'wait_train_exit' -State 'running' -Message $waitMessage
            Start-Sleep -Seconds 60
        }
    }
    Write-Status -Stage 'train' -State 'completed' -Message 'skip-train mode'
}

$ExportArgs = @(
    'tools/analysis_tools/export_redet_experiment.py',
    '--work-dir',
    $WorkDir
)
if (-not $SkipBenchmark) {
    $ExportArgs += '--benchmark'
}
Invoke-And-Tee -Stage 'export' -Arguments $ExportArgs

$SummaryArgs = @(
    'tools/analysis_tools/summarize_redet_ablations.py',
    '--roots',
    (Join-Path $RepoRoot 'work_dirs'),
    (Join-Path $RepoRoot 'output_2'),
    (Join-Path $RepoRoot 'output_3'),
    (Join-Path $RepoRoot 'output_4'),
    '--out-dir',
    $SummaryRoot
)
Invoke-And-Tee -Stage 'summarize' -Arguments $SummaryArgs

$PlotArgs = @(
    'tools/analysis_tools/plot_redet_ablations.py',
    '--summary-csv',
    (Join-Path $SummaryRoot 'ablation_summary.csv'),
    '--out-dir',
    (Join-Path $SummaryRoot 'figures'),
    '--formats',
    'png',
    'pdf'
)
Invoke-And-Tee -Stage 'plot' -Arguments $PlotArgs

Write-Status -Stage 'package' -State 'running'

$FinalSummaryPath = Join-Path $WorkDir 'final_summary.json'
$ExperimentMetaPath = Join-Path $WorkDir 'experiment_meta.json'
$GradTopologyJson = Join-Path $WorkDir 'grad_topology.json'
$GradTopologyTxt = Join-Path $WorkDir 'grad_topology.txt'
$MetricsEpochJson = Join-Path $WorkDir 'metrics_epoch.json'
$MetricsEpochCsv = Join-Path $WorkDir 'metrics_epoch.csv'
$SpeedJson = Join-Path $WorkDir 'speed.json'

Copy-IfExists -Source $FinalSummaryPath -Destination $OutputDir
Copy-IfExists -Source $ExperimentMetaPath -Destination $OutputDir
Copy-IfExists -Source $GradTopologyJson -Destination $OutputDir
Copy-IfExists -Source $GradTopologyTxt -Destination $OutputDir
Copy-IfExists -Source $MetricsEpochJson -Destination $OutputDir
Copy-IfExists -Source $MetricsEpochCsv -Destination $OutputDir
Copy-IfExists -Source $SpeedJson -Destination $OutputDir
Copy-IfExists -Source $PipelineLog -Destination $OutputDir
Copy-IfExists -Source $PipelineStatus -Destination $OutputDir

$CopiedConfig = Get-ChildItem -Path $WorkDir -Filter '*.py' -File -ErrorAction SilentlyContinue | Select-Object -First 1
if ($null -ne $CopiedConfig) {
    Copy-Item -Force $CopiedConfig.FullName $OutputDir
}

$LatestRunDir = Get-ChildItem -Path $WorkDir -Directory -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime |
    Select-Object -Last 1
if ($null -ne $LatestRunDir) {
    Copy-Item -Recurse -Force $LatestRunDir.FullName (Join-Path $OutputDir $LatestRunDir.Name)
}

$FinalSummary = $null
if (Test-Path $FinalSummaryPath) {
    $FinalSummary = Get-Content -Raw $FinalSummaryPath | ConvertFrom-Json
    if ($FinalSummary.best_checkpoint) {
        Copy-Item -Force $FinalSummary.best_checkpoint (Join-Path $OutputDir (Split-Path $FinalSummary.best_checkpoint -Leaf))
    }
    if ($FinalSummary.final_checkpoint) {
        Copy-Item -Force $FinalSummary.final_checkpoint (Join-Path $OutputDir (Split-Path $FinalSummary.final_checkpoint -Leaf))
    }
}

Copy-IfExists -Source $SummaryRoot -Destination (Join-Path $OutputRoot 'summary_all')

if ($null -ne $FinalSummary) {
    $summaryLines = @(
        "# $ExperimentName",
        "",
        "- best_epoch: $($FinalSummary.best_epoch)",
        "- best_mAP: $($FinalSummary.best_mAP)",
        "- final_epoch: $($FinalSummary.final_epoch)",
        "- final_epoch_mAP: $($FinalSummary.final_epoch_mAP)",
        "- best_checkpoint: $($FinalSummary.best_checkpoint)",
        "- final_checkpoint: $($FinalSummary.final_checkpoint)"
    )
    $summaryLines -join "`r`n" | Set-Content -Encoding UTF8 (Join-Path $OutputDir 'summary.md')
}

$ZipPath = Join-Path $RepoRoot "output_$OutputIndex.zip"
if (Test-Path $ZipPath) {
    Remove-Item -Force $ZipPath
}
Compress-Archive -Path (Join-Path $OutputRoot '*') -DestinationPath $ZipPath -Force

Write-Status -Stage 'done' -State 'completed' -Message 'pipeline finished successfully'
