@echo off
REM ===========================================================================
REM  Stop the backend (8000) and frontend (8501) servers.
REM ===========================================================================
title Stop Cyber Forensic ^& Legal Assistant
powershell -ExecutionPolicy Bypass -NoProfile -Command ^
  "foreach ($port in 8000,8501) { try { Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction Stop | Select-Object -ExpandProperty OwningProcess -Unique | ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue; Write-Host ('Stopped process on port {0} (PID {1})' -f $port, $_) -ForegroundColor Green } } catch { Write-Host ('Tidak ada server di port {0}' -f $port) -ForegroundColor Yellow } }"
echo.
pause >nul
