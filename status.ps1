$root = $PSScriptRoot
Set-Location $root
$state = Join-Path $root 'state'
Write-Host '=== AI StudyMate status ===' -ForegroundColor Cyan
$streamlitPidFile = Join-Path $state 'streamlit.pid'
if (Test-Path $streamlitPidFile) {
    $p = 0; [void][int]::TryParse((Get-Content $streamlitPidFile -Raw).Trim(), [ref]$p)
    if ($p -gt 0 -and (Get-Process -Id $p -ErrorAction SilentlyContinue)) { Write-Host "Streamlit: running (PID $p)" -ForegroundColor Green }
    else { Write-Host 'Streamlit: stopped (stale PID file)' -ForegroundColor Yellow }
} else { Write-Host 'Streamlit: stopped' }
$pythonExe = Join-Path $root '.venv\Scripts\python.exe'
if (Test-Path $pythonExe) { & $pythonExe -m app.lifecycle status }
else { Write-Host 'Python environment: not installed' }
$monitorPidFile = Join-Path $state 'monitor.pid'
if (Test-Path $monitorPidFile) {
    $mp = 0; [void][int]::TryParse((Get-Content $monitorPidFile -Raw).Trim(), [ref]$mp)
    if ($mp -gt 0 -and (Get-Process -Id $mp -ErrorAction SilentlyContinue)) { Write-Host "Idle monitor: running (PID $mp)" -ForegroundColor Green }
    else { Write-Host 'Idle monitor: stopped/stale' -ForegroundColor Yellow }
} else { Write-Host 'Idle monitor: not running' }
Write-Host "Persistent data: $(Join-Path $root 'data')"
