@echo off
setlocal
cd /d "%~dp0"

set "HOST=127.0.0.1"
set "PORT=8420"
title CoinCAM Server - Local Only (%HOST%:%PORT%)

echo Stopping any running CoinCAM server on port %PORT%...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$conns = Get-NetTCPConnection -LocalPort %PORT% -State Listen -ErrorAction SilentlyContinue; " ^
  "foreach ($c in $conns) { " ^
  "  $p = Get-CimInstance Win32_Process -Filter ('ProcessId=' + $c.OwningProcess) -ErrorAction SilentlyContinue; " ^
  "  if ($p) { " ^
  "    $parent = Get-CimInstance Win32_Process -Filter ('ProcessId=' + $p.ParentProcessId) -ErrorAction SilentlyContinue; " ^
  "    if ($parent -and $parent.Name -match 'python' -and $parent.CommandLine -match 'run\.py|uvicorn') { Stop-Process -Id $parent.ProcessId -Force -ErrorAction SilentlyContinue }; " ^
  "    Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue " ^
  "  } " ^
  "}"

timeout /t 1 /nobreak >nul
echo Starting CoinCAM at http://%HOST%:%PORT% ^(localhost only, auto-reload enabled, no new browser tab^)...
start "CoinCAM Server - Local Only (%HOST%:%PORT%)" cmd /k "cd /d ""%~dp0"" && .\.venv\Scripts\python.exe run.py --host %HOST% --port %PORT% --reload --no-browser %*"
