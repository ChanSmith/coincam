@echo off
cd /d "%~dp0"
title CoinCAM Server - LAN (Port 8420)

echo Starting CoinCAM on 0.0.0.0:8420 (accessible from other devices on your local network)...

:: Stop any existing CoinCAM server (and its reloader parent) on port 8420
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$conns = Get-NetTCPConnection -LocalPort 8420 -State Listen -ErrorAction SilentlyContinue; " ^
  "foreach ($c in $conns) { " ^
  "  $p = Get-CimInstance Win32_Process -Filter ('ProcessId=' + $c.OwningProcess) -ErrorAction SilentlyContinue; " ^
  "  if ($p) { " ^
  "    $parent = Get-CimInstance Win32_Process -Filter ('ProcessId=' + $p.ParentProcessId) -ErrorAction SilentlyContinue; " ^
  "    if ($parent -and $parent.Name -match 'python' -and $parent.CommandLine -match 'run\.py') { Stop-Process -Id $parent.ProcessId -Force -ErrorAction SilentlyContinue }; " ^
  "    Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue " ^
  "  } " ^
  "}"

.\.venv\Scripts\python.exe run.py --host 0.0.0.0 --reload %*
pause
