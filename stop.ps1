$ErrorActionPreference = 'Continue'
$root = $PSScriptRoot
$state = Join-Path $root 'state'
$operationsDir = Join-Path $state 'active_operations'

function Get-ProcessInfoById([int]$ProcessId) {
    Get-CimInstance Win32_Process -Filter "ProcessId = $ProcessId" -ErrorAction SilentlyContinue
}
function Stop-TrackedProcess([string]$PidFile, [scriptblock]$Validator, [string]$Label) {
    if (-not (Test-Path $PidFile)) { Write-Host "${Label}: not tracked/running."; return }
    $pidValue = 0
    [void][int]::TryParse((Get-Content $PidFile -Raw).Trim(), [ref]$pidValue)
    if ($pidValue -le 0) { Remove-Item $PidFile -Force; return }
    $proc = Get-ProcessInfoById $pidValue
    if (-not $proc) { Remove-Item $PidFile -Force; Write-Host "${Label}: already stopped."; return }
    if (& $Validator $proc) {
        & taskkill.exe /PID $pidValue /T /F | Out-Null
        Write-Host "$Label stopped (PID $pidValue)." -ForegroundColor Green
    } else {
        Write-Warning "$Label PID $pidValue failed ownership validation; it was not stopped."
    }
    Remove-Item $PidFile -Force
}

$monitorPath = (Join-Path $root 'monitor.ps1').ToLower()
$deadline = (Get-Date).AddMinutes(10)
while (Test-Path $operationsDir) {
    $active = @()
    Get-ChildItem $operationsDir -Filter '*.json' -File | ForEach-Object {
        try {
            $op = Get-Content $_.FullName -Raw | ConvertFrom-Json
            $opAge = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() - [double]$op.started_epoch
            if ((Get-Process -Id ([int]$op.pid) -ErrorAction SilentlyContinue) -and $opAge -lt 14400) { $active += $_.FullName }
            else { Remove-Item $_.FullName -Force }
        } catch { Remove-Item $_.FullName -Force }
    }
    if ($active.Count -eq 0) { break }
    if ((Get-Date) -ge $deadline) { Write-Warning 'A document/model operation is still running. Nothing else was stopped to protect the data. Retry stop.bat after it finishes.'; exit 1 }
    Write-Host 'An upload/indexing/model operation is still running. Waiting before shutdown...' -ForegroundColor Yellow
    Start-Sleep -Seconds 10
}
Stop-TrackedProcess (Join-Path $state 'monitor.pid') { param($p) ([string]$p.CommandLine).ToLower().Contains($monitorPath) } 'AI StudyMate idle monitor'

$appPath = (Join-Path $root 'app\app.py').ToLower()
Stop-TrackedProcess (Join-Path $state 'streamlit.pid') { param($p) (([string]$p.CommandLine).ToLower().Contains($appPath) -and ([string]$p.CommandLine).ToLower().Contains('streamlit')) } 'AI StudyMate Streamlit'

# Stop only the exact Ollama serve process launched and recorded by this app.
$ownerFile = Join-Path $state 'ollama-owned.json'
if (Test-Path $ownerFile) {
    try { $owner = Get-Content $ownerFile -Raw | ConvertFrom-Json } catch { $owner = $null }
    if ($owner) {
        $pidValue = [int]$owner.pid
        $proc = Get-ProcessInfoById $pidValue
        if ($proc) {
            $sameExe = ([string]$proc.ExecutablePath).Trim().ToLower() -eq ([string]$owner.executable).Trim().ToLower()
            $isServe = ([string]$proc.CommandLine) -match '(?i)ollama(\.exe)?\s+serve'
            $started = [DateTimeOffset]::FromUnixTimeSeconds([long]$owner.started_epoch).UtcDateTime
            $created = [Management.ManagementDateTimeConverter]::ToDateTime($proc.CreationDate).ToUniversalTime()
            $sameInstance = [Math]::Abs(($created - $started).TotalSeconds) -lt 30
            if ($sameExe -and $isServe -and $sameInstance) {
                & taskkill.exe /PID $pidValue /T /F | Out-Null
                Write-Host "AI StudyMate-owned Ollama stopped (PID $pidValue)." -ForegroundColor Green
            } else { Write-Warning 'Ollama ownership validation failed; leaving the process running.' }
        } else { Write-Host 'AI StudyMate-owned Ollama is already stopped.' }
    }
    Remove-Item $ownerFile -Force
}
Write-Host 'Persistent student profiles, SQLite and ChromaDB data were not modified.' -ForegroundColor Cyan
