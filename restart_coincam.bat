@echo off
cd /d "%~dp0"

set "BIND_HOST=127.0.0.1"
if /I "%~1"=="--lan" set "BIND_HOST=0.0.0.0"

echo Stopping any running CoinCAM server on port 8420...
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

timeout /t 1 /nobreak >nul
if "%BIND_HOST%"=="0.0.0.0" (
  echo Starting CoinCAM on 0.0.0.0:8420 ^(LAN access, auto-reload enabled, no new browser tab^)...
) else (
  echo Starting CoinCAM on 127.0.0.1:8420 ^(localhost only, auto-reload enabled, no new browser tab^)...
)
start "CoinCAM Server (Port 8420)" cmd /k "cd /d ""%~dp0"" && .\.venv\Scripts\python.exe run.py --host %BIND_HOST% --reload --no-browser"
