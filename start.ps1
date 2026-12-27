$ErrorActionPreference = 'Stop'
# Conservative CPU-only Ollama defaults for 8 GB RAM systems.
$env:OLLAMA_NUM_PARALLEL = '1'
$env:OLLAMA_MAX_LOADED_MODELS = '1'
$env:OLLAMA_MAX_QUEUE = '8'
Set-Location $PSScriptRoot
$state = Join-Path $PSScriptRoot 'state'
$logs = Join-Path $PSScriptRoot 'logs'
New-Item -ItemType Directory -Force -Path $state, $logs | Out-Null

function Get-ProcessInfoById([int]$ProcessId) {
    Get-CimInstance Win32_Process -Filter "ProcessId = $ProcessId" -ErrorAction SilentlyContinue
}

# Do not launch a second copy if the tracked Streamlit process is still ours.
$streamlitPidFile = Join-Path $state 'streamlit.pid'
if (Test-Path $streamlitPidFile) {
    $oldPid = 0
    [void][int]::TryParse((Get-Content $streamlitPidFile -Raw).Trim(), [ref]$oldPid)
    if ($oldPid -gt 0) {
        $old = Get-ProcessInfoById $oldPid
        if ($old -and $old.CommandLine -and $old.CommandLine.ToLower().Contains((Join-Path $PSScriptRoot 'app\app.py').ToLower())) {
            $monitorPidFile = Join-Path $state 'monitor.pid'
            $monitorAlive = $false
            if (Test-Path $monitorPidFile) {
                $existingMonitorPid = 0
                [void][int]::TryParse((Get-Content $monitorPidFile -Raw).Trim(), [ref]$existingMonitorPid)
                if ($existingMonitorPid -gt 0) {
                    $existingMonitor = Get-ProcessInfoById $existingMonitorPid
                    $monitorAlive = $existingMonitor -and ([string]$existingMonitor.CommandLine).ToLower().Contains((Join-Path $PSScriptRoot 'monitor.ps1').ToLower())
                }
            }
            if (-not $monitorAlive) {
                $monitorScript = Join-Path $PSScriptRoot 'monitor.ps1'
                $newMonitor = Start-Process -FilePath 'powershell.exe' -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File',"`"$monitorScript`"") -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru
                Set-Content -Path $monitorPidFile -Value $newMonitor.Id -NoNewline
            }
            Write-Host "AI StudyMate is already running (PID $oldPid) at http://localhost:8501" -ForegroundColor Green
            Start-Process 'http://localhost:8501'
            exit 0
        }
    }
    Remove-Item $streamlitPidFile -Force -ErrorAction SilentlyContinue
}

$listener = Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue
if ($listener) { throw 'Port 8501 is already in use by another application. Close it or change the configured Streamlit port before starting AI StudyMate.' }

$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) { throw 'Python 3.11 or 3.12 is required. Install from https://www.python.org/downloads/ and enable Add Python to PATH.' }
$version = & python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
if ($version -notin @('3.11','3.12')) { Write-Warning "Detected Python $version. Python 3.11 or 3.12 is recommended." }
if (-not (Test-Path '.venv')) { python -m venv .venv }
$pythonExe = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
& $pythonExe -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'Could not upgrade pip.' }
& $pythonExe -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Python dependency installation failed.' }

$ollama = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $ollama) {
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if (-not $winget) { throw 'Install Ollama manually from https://ollama.com/download/windows, then run start.bat again.' }
    winget install --id Ollama.Ollama -e --accept-package-agreements --accept-source-agreements
    if ($LASTEXITCODE -ne 0) { throw 'Ollama installation failed. Install it manually and rerun start.bat.' }
    $env:Path += ';' + "$env:LOCALAPPDATA\Programs\Ollama"
    $ollama = Get-Command ollama -ErrorAction SilentlyContinue
    if (-not $ollama) { throw 'Ollama was installed. Restart Windows or PowerShell, then run start.bat again.' }
}

Write-Host 'Checking/starting Ollama. An already-running external Ollama service will not be claimed or stopped.' -ForegroundColor Yellow
& $pythonExe -m app.lifecycle ensure
if ($LASTEXITCODE -ne 0) { throw 'Ollama could not be started. See logs\ollama.log.' }
Write-Host 'Checking/downloading Qwen 2.5 3B (first run may take several GB).' -ForegroundColor Yellow
& $ollama.Source pull qwen2.5:3b
if ($LASTEXITCODE -ne 0) { throw 'Qwen model download failed. Run: ollama pull qwen2.5:3b' }
Write-Host 'Checking/downloading the local embedding model.' -ForegroundColor Yellow
& $pythonExe -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); print('Embedding model ready.')"
if ($LASTEXITCODE -ne 0) { throw 'Embedding model download failed.' }

# Initialize the activity clock before the hidden idle monitor starts.
& $pythonExe -m app.lifecycle touch
$appPath = Join-Path $PSScriptRoot 'app\app.py'
$outLog = Join-Path $logs 'streamlit.out.log'
$errLog = Join-Path $logs 'streamlit.err.log'
$streamlitArgs = "-m streamlit run `"$appPath`" --server.address 127.0.0.1 --server.port 8501 --server.headless true"
$streamlit = Start-Process -FilePath $pythonExe -ArgumentList $streamlitArgs -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput $outLog -RedirectStandardError $errLog
Set-Content -Path $streamlitPidFile -Value $streamlit.Id -NoNewline

$monitorPidFile = Join-Path $state 'monitor.pid'
$monitorScript = Join-Path $PSScriptRoot 'monitor.ps1'
$monitor = Start-Process -FilePath 'powershell.exe' -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File',"`"$monitorScript`"") -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru
Set-Content -Path $monitorPidFile -Value $monitor.Id -NoNewline

Start-Sleep -Seconds 3
$check = Get-ProcessInfoById $streamlit.Id
if (-not $check) { throw "Streamlit did not stay running. Check $errLog" }
Write-Host 'AI StudyMate is running at http://localhost:8501' -ForegroundColor Green
Write-Host 'Ollama will be stopped after 10 minutes without app activity, if AI StudyMate started it.' -ForegroundColor Cyan
Start-Process 'http://localhost:8501'
