$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'stop.ps1')
if ($LASTEXITCODE -eq 1) { exit 1 }
Start-Sleep -Seconds 2
& (Join-Path $PSScriptRoot 'start.ps1')
