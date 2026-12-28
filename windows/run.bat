@echo off
setlocal
title Souffly
cd /d "%~dp0.."
if not exist "windows\.venv\Scripts\python.exe" (
  echo Souffly is not set up yet. Please run setup.bat first.
  pause
  exit /b 1
)
"windows\.venv\Scripts\python.exe" -m souffly %*
set "CODE=%ERRORLEVEL%"
rem Keep the window open so that messages can be read
if not "%CODE%"=="0" pause
if /i "%~1"=="check" if "%CODE%"=="0" pause
if /i "%~1"=="devices" if "%CODE%"=="0" pause
exit /b %CODE%
