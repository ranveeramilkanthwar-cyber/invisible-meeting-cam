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
echo   Thanos Pinch-Invisible Camera (DirectML GPU + NPU)
echo ==========================================================
echo   Controls:
echo     - PINCH (thumb + index) : Vanish / Reappear
echo     - B                     : Capture clean room (3s)
echo     - Space                 : Manual toggle
echo     - H                     : Hide / Show HUD
echo     - Q                     : Quit
echo ==========================================================
echo.

"%PY_EXE%" "%ROOT_DIR%thanos_vcam.py"
if errorlevel 1 pause
