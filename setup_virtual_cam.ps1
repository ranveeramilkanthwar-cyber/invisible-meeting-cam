# One-Click Windows Virtual Camera & DirectML (GPU + NPU) Setup
Write-Host "=== Thanos Pinch-Invisible Camera Setup ===" -ForegroundColor Yellow

# 1. Check / Install OBS Studio (provides the Windows OBS Virtual Camera driver)
$obsPath = "C:\Program Files\obs-studio\bin\64bit\obs64.exe"
if (-not (Test-Path $obsPath)) {
    Write-Host "[1/2] Installing OBS Studio via winget (provides OBS Virtual Camera for Zoom, Meet, Teams)..." -ForegroundColor Cyan
    winget install --id OBSProject.OBSStudio --accept-package-agreements --accept-source-agreements
} else {
    Write-Host "[1/2] OBS Studio already installed." -ForegroundColor Green
}

# 2. Find Python 3.12 (uv-managed or standard install) and install vendor dependencies
$uvPy = Join-Path $env:APPDATA "uv\python\cpython-3.12-windows-x86_64-none\python.exe"
$stdPy = Join-Path $env:LocalAppData "Programs\Python\Python312\python.exe"
$pyExe = if (Test-Path $uvPy) { $uvPy } elseif (Test-Path $stdPy) { $stdPy } else { "python" }

Write-Host "[2/2] Installing DirectML (GPU + NPU), OpenCV, NumPy & pyvirtualcam into vendor/..." -ForegroundColor Cyan
if (Get-Command uv -ErrorAction SilentlyContinue) {
    uv pip install --python $pyExe --target (Join-Path $PSScriptRoot "vendor") -r (Join-Path $PSScriptRoot "requirements.txt")
} else {
    & $pyExe -m pip install --target (Join-Path $PSScriptRoot "vendor") -r (Join-Path $PSScriptRoot "requirements.txt")
}

Write-Host "`nSetup Complete! Double-click Run_Thanos_Cam.bat or Run_For_Meetings.bat." -ForegroundColor Green
