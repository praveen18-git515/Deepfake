 # FalsifyX Server Launcher for PowerShell
$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

$venvPython = "$env:LOCALAPPDATA\FalsifyX\venvs\phase2\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    $venvPython = "$scriptDir\.venv\Scripts\python.exe"
}
if (-not (Test-Path $venvPython) -and $env:VIRTUAL_ENV) {
    $venvPython = "$env:VIRTUAL_ENV\Scripts\python.exe"
}
if (-not (Test-Path $venvPython)) {
    $cmdPython = Get-Command python -ErrorAction SilentlyContinue
    if ($cmdPython) {
        $venvPython = $cmdPython.Source
    }
}

if (-not (Test-Path $venvPython)) {
    Write-Host "[ERROR] Python environment not found. Please activate your virtual environment or set up Python 3.11." -ForegroundColor Red
    exit 1
}

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "          FalsifyX - AI Content & DeepFake Detection Server" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "[INFO] Environment: $venvPython" -ForegroundColor Gray
Write-Host "[INFO] Starting Flask server on http://127.0.0.1:5000 ..." -ForegroundColor Green
Write-Host "[INFO] Press Ctrl+C to stop the server." -ForegroundColor Yellow
Write-Host ""

& $venvPython app\main.py 