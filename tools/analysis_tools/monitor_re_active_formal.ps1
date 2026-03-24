$ErrorActionPreference = 'SilentlyContinue'

$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$statusPath = Join-Path $repoRoot 'output_6\re_active_formal_status.json'

function Get-LatestJsonLine {
    param([string]$Path)
    if (-not (Test-Path $Path)) { return $null }
    $line = Get-Content $Path -Tail 1
    if ([string]::IsNullOrWhiteSpace($line)) { return $null }
    try { return $line | ConvertFrom-Json } catch { return $null }
}

function Get-LatestLogProgress {
    param([string]$WorkDir)
    $log = Get-ChildItem (Join-Path $WorkDir '*\*.log') -File -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime | Select-Object -Last 1
    if (-not $log) { return $null }
    $lines = Get-Content $log.FullName -Tail 50
    $match = $null
    foreach ($line in ($lines | Select-Object -Reverse)) {
        if ($line -match 'Epoch\((train|val)\)\s+\[(\d+)\]\[(\d+)\/(\d+)\]') {
            $match = [pscustomobject]@{
                mode = $matches[1]
                epoch = [int]$matches[2]
                iter = [int]$matches[3]
                total_iter = [int]$matches[4]
                raw = $line
            }
            break
        }
    }
    return $match
}

while ($true) {
    if (-not (Test-Path $statusPath)) {
        Write-Host 'status file not found:' $statusPath
        Start-Sleep 3
        continue
    }

    $status = Get-Content $statusPath | ConvertFrom-Json
    $current = [string]$status.current_experiment
    $completed = [int]$status.completed_experiments
    $total = [int]$status.total_experiments
    $state = [string]$status.state
    $step = [string]$status.step

    $overallPercent = if ($total -gt 0) { [math]::Round(($completed / $total) * 100, 1) } else { 0 }
    $detailPercent = 0
    $detailStatus = "state=$state step=$step"

    if (-not [string]::IsNullOrWhiteSpace($current)) {
        $workDir = Join-Path $repoRoot ("work_dirs\" + $current)
        $scalar = Get-ChildItem (Join-Path $workDir '*\vis_data\scalars.json') -File -ErrorAction SilentlyContinue |
            Sort-Object LastWriteTime | Select-Object -Last 1
        $latest = $null
        if ($scalar) {
            $latest = Get-LatestJsonLine -Path $scalar.FullName
        }
        $logProgress = Get-LatestLogProgress -WorkDir $workDir

        if ($logProgress) {
            $detailPercent = if ($logProgress.total_iter -gt 0) {
                [math]::Round(($logProgress.iter / $logProgress.total_iter) * 100, 1)
            } else { 0 }
            if ($latest) {
                $detailStatus = "exp=$current epoch=$($latest.epoch) iter=$($logProgress.iter)/$($logProgress.total_iter) loss=$([double]$latest.loss) lr=$([double]$latest.lr)"
            } else {
                $detailStatus = "exp=$current epoch=$($logProgress.epoch) iter=$($logProgress.iter)/$($logProgress.total_iter)"
            }
            $overallPercent = if ($total -gt 0) {
                [math]::Round((($completed + ($detailPercent / 100.0)) / $total) * 100, 1)
            } else { $detailPercent }
        } elseif ($latest) {
            $detailStatus = "exp=$current epoch=$($latest.epoch) iter=$($latest.iter) loss=$([double]$latest.loss) lr=$([double]$latest.lr)"
        } else {
            $detailStatus = "exp=$current state=$state step=$step"
        }
    }

    Write-Progress -Id 1 -Activity 'RE Active Formal Rerun' -Status $detailStatus -PercentComplete $overallPercent
    Write-Progress -Id 2 -ParentId 1 -Activity 'Current Experiment' -Status $detailStatus -PercentComplete $detailPercent

    if ($state -eq 'completed' -or $state -eq 'failed') {
        Write-Host ''
        Write-Host "queue state: $state"
        if (-not [string]::IsNullOrWhiteSpace($status.message)) {
            Write-Host $status.message
        }
        break
    }

    Start-Sleep 5
}
