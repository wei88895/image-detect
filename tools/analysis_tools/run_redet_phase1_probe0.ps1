param(
    [string]$PythonExe = 'C:\Users\26021\miniconda3\envs\quant\python.exe',
    [string]$SummaryOutDir = 'output_5\paper_report',
    [switch]$Benchmark
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $RepoRoot

$Experiments = @(
    'redet_plain_probe0',
    'redet_decoupled_probe0',
    'redet_decoupled_kd_probe0',
    'redet_decoupled_re_probe0',
    'redet_decoupled_kdre_probe0'
)

$StatusPath = Join-Path $RepoRoot 'output_5\phase1_probe0_status.json'
$LogPath = Join-Path $RepoRoot 'output_5\phase1_probe0_live.log'
$SummaryOutDir = Join-Path $RepoRoot $SummaryOutDir
$FiguresOutDir = Join-Path $SummaryOutDir 'figures'
$TablesOutDir = Join-Path $SummaryOutDir 'tables'

New-Item -ItemType Directory -Force -Path (Split-Path $StatusPath -Parent) | Out-Null
New-Item -ItemType Directory -Force -Path $SummaryOutDir | Out-Null

function Write-Status {
    param(
        [string]$Stage,
        [string]$State,
        [string]$CurrentExperiment = '',
        [string]$Message = ''
    )
    $payload = [ordered]@{
        stage = $Stage
        state = $State
        current_experiment = $CurrentExperiment
        experiments = $Experiments
        summary_out_dir = $SummaryOutDir
        tables_out_dir = $TablesOutDir
        figures_out_dir = $FiguresOutDir
        log_path = $LogPath
        updated_at = (Get-Date).ToString('s')
        message = $Message
    }
    $payload | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 $StatusPath
}

function Invoke-And-Tee {
    param(
        [string[]]$Arguments,
        [string]$Stage,
        [string]$CurrentExperiment = ''
    )
    Write-Status -Stage $Stage -State 'running' -CurrentExperiment $CurrentExperiment -Message ($Arguments -join ' ')
    & $PythonExe @Arguments 2>&1 | Tee-Object -FilePath $LogPath -Append
    if ($LASTEXITCODE -ne 0) {
        Write-Status -Stage $Stage -State 'failed' -CurrentExperiment $CurrentExperiment -Message "exit_code=$LASTEXITCODE"
        throw "Stage '$Stage' failed with exit code $LASTEXITCODE"
    }
    Write-Status -Stage $Stage -State 'completed' -CurrentExperiment $CurrentExperiment
}

function Should-SkipExperiment {
    param([string]$ExperimentName)
    $WorkDir = Join-Path $RepoRoot "work_dirs\$ExperimentName"
    $MetaPath = Join-Path $WorkDir 'experiment_meta.json'
    $SummaryPath = Join-Path $WorkDir 'final_summary.json'
    $MetricsCsvPath = Join-Path $WorkDir 'metrics_epoch.csv'
    return (Test-Path $MetaPath) -and (Test-Path $SummaryPath) -and (Test-Path $MetricsCsvPath)
}

Write-Status -Stage 'init' -State 'running'

foreach ($ExperimentName in $Experiments) {
    if (Should-SkipExperiment -ExperimentName $ExperimentName) {
        Write-Status -Stage 'skip_existing' -State 'completed' -CurrentExperiment $ExperimentName -Message 'existing structured artifacts found'
        continue
    }

    $Args = @(
        'tools/analysis_tools/launch_redet_ablation.py',
        '--experiments',
        $ExperimentName
    )
    if ($Benchmark) {
        $Args += '--benchmark'
    }
    Invoke-And-Tee -Arguments $Args -Stage 'train_export' -CurrentExperiment $ExperimentName
}

Invoke-And-Tee -Arguments @(
    'scripts/analysis/build_plot_dataset.py',
    '--roots',
    'output_1',
    'output_2',
    'output_3',
    'output_4',
    'output_5',
    'work_dirs',
    '--out-dir',
    $SummaryOutDir
) -Stage 'rebuild_summary'

Invoke-And-Tee -Arguments @(
    'scripts/analysis/render_ablation_table.py',
    '--summary',
    (Join-Path $SummaryOutDir 'plot_ready_summary.csv'),
    '--out-dir',
    $TablesOutDir
) -Stage 'rebuild_table'

$InlinePlot = @'
from pathlib import Path
import os
import sys

repo_root = Path.cwd()
analysis_dir = repo_root / 'scripts' / 'analysis'
sys.path.insert(0, str(analysis_dir))

import plot_paper_style
from common import WarningCollector, load_summary_rows

summary_root = Path(os.environ['PHASE1_SUMMARY_OUT_DIR'])
summary_path = summary_root / 'plot_ready_summary.csv'
out_dir = summary_root / 'figures'
warnings_path = summary_root / 'plotting_warnings.txt'

plt = plot_paper_style.init_matplotlib()
rows = load_summary_rows(summary_path)
warnings = WarningCollector()
plot_paper_style.plot_main_ablation(plt, rows, out_dir, ['png', 'pdf'], warnings)
plot_paper_style.plot_epoch_compare(plt, rows, out_dir, ['png', 'pdf'], 0, warnings)
warnings.write(warnings_path, append=True)
print(f'Updated fig01/fig02 under {out_dir.resolve()}')
'@

Write-Status -Stage 'rebuild_figures' -State 'running'
$env:PHASE1_SUMMARY_OUT_DIR = $SummaryOutDir
$InlinePlot | & $PythonExe - 2>&1 | Tee-Object -FilePath $LogPath -Append
Remove-Item Env:\PHASE1_SUMMARY_OUT_DIR -ErrorAction SilentlyContinue
if ($LASTEXITCODE -ne 0) {
    Write-Status -Stage 'rebuild_figures' -State 'failed' -Message "exit_code=$LASTEXITCODE"
    throw "Stage 'rebuild_figures' failed with exit code $LASTEXITCODE"
}
Write-Status -Stage 'rebuild_figures' -State 'completed'

Write-Status -Stage 'done' -State 'completed' -Message 'Phase 1 probe-off queue finished'
