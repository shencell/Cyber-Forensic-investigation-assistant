@echo off
REM ===========================================================================
REM  One-click launcher for the Cyber Forensic & Legal Investigation Assistant.
REM  Just double-click this file.
REM ===========================================================================
title Cyber Forensic ^& Legal Assistant - Launcher
powershell -ExecutionPolicy Bypass -NoProfile -File "%~dp0run.ps1" %*
echo.
echo Launcher selesai. Tekan tombol apa saja untuk menutup window ini.
echo (Backend dan frontend tetap berjalan di window terpisah.)
pause >nul
