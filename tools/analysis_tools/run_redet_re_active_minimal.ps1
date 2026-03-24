$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$pythonExe = 'C:\Users\26021\miniconda3\envs\quant\python.exe'
$statusPath = Join-Path $repoRoot 'output_6\re_active_formal_status.json'
$liveLogPath = Join-Path $repoRoot 'output_6\re_active_formal_live.log'

$experiments = @(
    @{
        Name = 'redet_decoupled_re_probe0_reactive_student'
        Config = 'configs/redet/redet_decoupled_re_probe0_reactive_student.py'
    },
    @{
        Name = 'redet_decoupled_kdre_probe0_reactive_student'
        Config = 'configs/redet/redet_decoupled_kdre_probe0_reactive_student.py'
    },
    @{
        Name = 'redet_decoupled_re_probe1_reactive_probe'
        Config = 'configs/redet/redet_decoupled_re_probe1_reactive_probe.py'
    }
)

function Write-Status {
    param(
        [string]$State,
        [string]$Experiment,
        [string]$Step,
        [int]$Completed
    )
    $payload = [ordered]@{
        timestamp = (Get-Date).ToString('s')
        state = $State
        current_experiment = $Experiment
        step = $Step
        completed_experiments = $Completed
        total_experiments = $experiments.Count
    }
    $payload | ConvertTo-Json -Depth 4 | Set-Content -Path $statusPath -Encoding UTF8
}

function Invoke-Step {
    param(
        [string[]]$Command,
        [string]$Experiment,
        [string]$Step,
        [int]$Completed
    )
    Write-Status -State 'running' -Experiment $Experiment -Step $Step -Completed $Completed
    "[$((Get-Date).ToString('s'))] $Experiment :: $Step :: $($Command -join ' ')" |
        Tee-Object -FilePath $liveLogPath -Append
    & $pythonExe @Command 2>&1 | Tee-Object -FilePath $liveLogPath -Append
}

Set-Location $repoRoot
New-Item -ItemType Directory -Force -Path (Split-Path $statusPath) | Out-Null
Set-Content -Path $liveLogPath -Value '' -Encoding UTF8

$completed = 0
foreach ($exp in $experiments) {
    $workDir = Join-Path $repoRoot ("work_dirs\" + $exp.Name)
    $hasFinal = Test-Path (Join-Path $workDir 'final_summary.json')
    $hasSpeed = Test-Path (Join-Path $workDir 'speed.json')
    $hasGrad = Test-Path (Join-Path $workDir 'gradient_diagnostics.csv')
    $hasGate = Test-Path (Join-Path $workDir 'gate_diagnostics.csv')
    $hasTeacher = Test-Path (Join-Path $workDir 'teacher_student_diagnostics.csv')

    if (-not ($hasFinal -and $hasSpeed -and $hasGrad -and $hasGate -and $hasTeacher)) {
        Invoke-Step -Command @('tools/train.py', $exp.Config, '--work-dir', ("work_dirs/" + $exp.Name)) `
            -Experiment $exp.Name -Step 'train' -Completed $completed
        Invoke-Step -Command @(
            'tools/analysis_tools/export_redet_experiment.py',
            '--work-dir', ("work_dirs/" + $exp.Name),
            '--benchmark',
            '--speed-count', '200',
            '--warmup', '20'
        ) -Experiment $exp.Name -Step 'export+benchmark' -Completed $completed
    } else {
        "[$((Get-Date).ToString('s'))] $($exp.Name) :: skip existing artifacts" |
            Tee-Object -FilePath $liveLogPath -Append
    }
    $completed += 1
}

Write-Status -State 'running' -Experiment 'summary_rebuild' -Step 'build_plot_dataset' -Completed $completed
Invoke-Step -Command @(
    'scripts/analysis/build_plot_dataset.py',
    '--roots', 'output_1', 'output_2', 'output_3', 'output_4', 'output_5', 'output_6', 'work_dirs',
    '--out-dir', 'output_6'
) -Experiment 'summary_rebuild' -Step 'build_plot_dataset' -Completed $completed

Invoke-Step -Command @(
    'scripts/analysis/render_ablation_table.py',
    '--summary', 'output_6/plot_ready_summary.csv',
    '--out-dir', 'output_6/tables'
) -Experiment 'summary_rebuild' -Step 'render_table' -Completed $completed

Invoke-Step -Command @(
    'scripts/analysis/plot_paper_style.py',
    '--summary', 'output_6/plot_ready_summary.csv',
    '--out-dir', 'output_6/paper_report_figures',
    '--formats', 'png', 'pdf'
) -Experiment 'summary_rebuild' -Step 'plot_paper_style' -Completed $completed

Write-Status -State 'completed' -Experiment '' -Step 'done' -Completed $completed
