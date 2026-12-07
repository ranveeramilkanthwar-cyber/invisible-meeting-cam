@echo off
setlocal
set "ROOT_DIR=%~dp0"
set "PYTHONPATH=%ROOT_DIR%vendor"

set "PY_EXE="
if exist "%APPDATA%\uv\python\cpython-3.12-windows-x86_64-none\python.exe" set "PY_EXE=%APPDATA%\uv\python\cpython-3.12-windows-x86_64-none\python.exe"
if not defined PY_EXE if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PY_EXE set "PY_EXE=python"

if not exist "%ROOT_DIR%vendor\onnxruntime" (
  echo Installing dependencies into vendor\...
  powershell -ExecutionPolicy Bypass -File "%ROOT_DIR%setup_virtual_cam.ps1"
)

echo ==========================================================
echo   Thanos Invisible Camera - MEETINGS VIRTUAL CAM MODE
echo   Works in Zoom, Google Meet, Teams, Discord, Windows Cam
echo ==========================================================
echo.

"%PY_EXE%" "%ROOT_DIR%thanos_vcam.py" --meetings
set "RC=%ERRORLEVEL%"

if "%RC%"=="2" (
  echo.
  echo [!] No Windows Virtual Camera driver ^(OBS Virtual Camera^) is installed yet.
  choice /C YN /M "Install OBS Studio (Virtual Camera driver) now via winget"
  if errorlevel 2 goto :end
  winget install --id OBSProject.OBSStudio --accept-package-agreements --accept-source-agreements
  echo.
  echo Retrying Meetings Virtual Camera...
  "%PY_EXE%" "%ROOT_DIR%thanos_vcam.py" --meetings
) else if not "%RC%"=="0" (
  pause
)

:end
