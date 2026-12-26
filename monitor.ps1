# Hidden watchdog: stops only the Ollama process recorded as AI StudyMate-owned.
$ErrorActionPreference = 'SilentlyContinue'
$root = $PSScriptRoot
$state = Join-Path $root 'state'
$log = Join-Path $root 'logs\lifecycle.log'
$activityFile = Join-Path $state 'last_activity.txt'
$ownerFile = Join-Path $state 'ollama-owned.json'
$operationsDir = Join-Path $state 'active_operations'
$idleSeconds = 1800

function Write-Log([string]$Message) {
    Add-Content -Path $log -Value ("{0:u} {1}" -f (Get-Date).ToUniversalTime(), $Message)
}
function Get-ProcessInfoById([int]$ProcessId) {
    Get-CimInstance Win32_Process -Filter "ProcessId = $ProcessId" -ErrorAction SilentlyContinue
}
function Stop-OwnedOllama {
    if (-not (Test-Path $ownerFile)) { return }
    try { $owner = Get-Content $ownerFile -Raw | ConvertFrom-Json } catch { return }
    $pidValue = [int]$owner.pid
    if ($pidValue -le 0) { Remove-Item $ownerFile -Force; return }
    $proc = Get-ProcessInfoById $pidValue
    if (-not $proc) { Remove-Item $ownerFile -Force; return }

    $expectedExe = [string]$owner.executable
    $actualExe = [string]$proc.ExecutablePath
    $cmd = [string]$proc.CommandLine
    $sameExe = $actualExe -and ($actualExe.Trim().ToLower() -eq $expectedExe.Trim().ToLower())
    $isServe = $cmd -match '(?i)ollama(\.exe)?\s+serve'
    $started = [DateTimeOffset]::FromUnixTimeSeconds([long]$owner.started_epoch).UtcDateTime
    $created = [Management.ManagementDateTimeConverter]::ToDateTime($proc.CreationDate).ToUniversalTime()
    $sameInstance = [Math]::Abs(($created - $started).TotalSeconds) -lt 30
    if ($sameExe -and $isServe -and $sameInstance) {
        Write-Log "Idle timeout reached. Stopping AI StudyMate-owned Ollama PID $pidValue."
        & taskkill.exe /PID $pidValue /T /F | Out-Null
        Start-Sleep -Seconds 2
        Remove-Item $ownerFile -Force
    } else {
        Write-Log "Ownership validation failed for PID $pidValue; refusing to stop it."
        Remove-Item $ownerFile -Force
    }
}

Write-Log 'Idle monitor started (30-minute timeout).'
while ($true) {
    Start-Sleep -Seconds 60
    if (-not (Test-Path $ownerFile)) { continue }

    # Do not stop the model while a generation is in progress. A stale lock is
    # discarded if its process has exited or the operation is implausibly old.
    $script:busy = $false
    if (Test-Path $operationsDir) {
        Get-ChildItem $operationsDir -Filter '*.json' -File | ForEach-Object {
            try {
                $op = Get-Content $_.FullName -Raw | ConvertFrom-Json
                $opAge = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() - [double]$op.started_epoch
                $opProc = Get-Process -Id ([int]$op.pid) -ErrorAction SilentlyContinue
                if ($opProc -and $opAge -lt 14400) { $script:busy = $true }
                else { Remove-Item $_.FullName -Force }
            } catch { Remove-Item $_.FullName -Force }
        }
    }
    if ($script:busy) { continue }

    try {
        if (-not (Test-Path $activityFile)) { continue }
        $last = [double](Get-Content $activityFile -Raw)
        $idle = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() - $last
        if ($idle -ge $idleSeconds) { Stop-OwnedOllama }
    } catch { Write-Log "Monitor error: $_" }
}
