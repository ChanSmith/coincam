@echo off
setlocal
cd /d "%~dp0"

set "HOST=0.0.0.0"
set "PORT=8420"
set "CONFIG_FILE=%~dp0lan.config"

if not exist "%CONFIG_FILE%" (
  echo Creating default lan.config at "%CONFIG_FILE%"...
  (
    echo # Local LAN server configuration ^(gitignored - edit for your machine^)
    echo # Use 0.0.0.0 to listen on all interfaces, or set a specific LAN IP ^(e.g. 192.168.1.50^)
    echo HOST=0.0.0.0
    echo PORT=8420
  ) > "%CONFIG_FILE%"
)

for /f "usebackq eol=# tokens=1,* delims==" %%A in ("%CONFIG_FILE%") do (
  for /f "tokens=1" %%K in ("%%A") do (
    for /f "tokens=1" %%V in ("%%B") do (
      if /I "%%K"=="HOST" set "HOST=%%V"
      if /I "%%K"=="PORT" set "PORT=%%V"
    )
  )
)

title CoinCAM Server - LAN (%HOST%:%PORT%)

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
echo Starting CoinCAM at http://%HOST%:%PORT% ^(LAN access, auto-reload enabled, no new browser tab^)...
start "CoinCAM Server - LAN (%HOST%:%PORT%)" cmd /k "cd /d ""%~dp0"" && .\.venv\Scripts\python.exe run.py --host %HOST% --port %PORT% --reload --no-browser %*"
