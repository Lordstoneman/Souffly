@echo off
rem Sets up Souffly on Windows: Python environment, packages, speech model.
rem %ERRORLEVEL% is compared directly: crashes have negative codes, which "if errorlevel 1" misses.
setlocal
title Souffly setup
cd /d "%~dp0.."

set "PY="
for %%V in (3.13 3.12 3.14 3.11 3.10) do if not defined PY call :try py -%%V
if not defined PY call :try python
if not defined PY call :try "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if defined PY goto :found

echo Python 3.10 or newer was not found.
where winget >nul 2>nul
if not "%ERRORLEVEL%"=="0" goto :nopython
choice /c YN /m "Install Python 3.13 now"
if errorlevel 2 goto :nopython
winget install --id Python.Python.3.13 -e --scope user
call :try "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if defined PY goto :found

:nopython
echo Please install Python 3.13 from https://www.python.org/downloads/
echo and then run setup.bat again.
goto :fail

:found
echo Using Python: %PY%
if exist "windows\.venv\Scripts\python.exe" goto :packages
if exist "windows\.venv" (
  echo The folder windows\.venv is incomplete. Please delete it and run setup.bat again.
  goto :fail
)
%PY% -m venv windows\.venv
if not "%ERRORLEVEL%"=="0" goto :fail

:packages
echo Installing packages ...
"windows\.venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if not "%ERRORLEVEL%"=="0" goto :fail
"windows\.venv\Scripts\python.exe" -c "import numpy, sounddevice, onnxruntime" 2>nul
if "%ERRORLEVEL%"=="0" goto :model

rem The recognition needs MSVCP140.dll. Python does not include it, and fresh systems lack it.
echo.
echo The Microsoft Visual C++ runtime is missing.
where winget >nul 2>nul
if not "%ERRORLEVEL%"=="0" goto :noload
choice /c YN /m "Install it from Microsoft now (Windows will ask for permission)"
if errorlevel 2 goto :noload
winget install --id Microsoft.VCRedist.2015+.x64 -e
"windows\.venv\Scripts\python.exe" -c "import numpy, sounddevice, onnxruntime"
if not "%ERRORLEVEL%"=="0" goto :noload

:model
if exist "models\sherpa-onnx-nemo-fast-conformer-ctc-en-de-es-fr-14288-int8\tokens.txt" goto :done
"windows\.venv\Scripts\python.exe" -m souffly download
if not "%ERRORLEVEL%"=="0" goto :fail

:done
echo.
echo Done. Double-click run.bat to start Souffly.
pause
exit /b 0

:noload
echo.
echo The packages cannot be loaded. Please install the Microsoft Visual C++ runtime:
echo https://aka.ms/vc14/vc_redist.x64.exe
echo Then restart the computer and run setup.bat again.

:fail
echo.
echo The setup did not finish.
pause
exit /b 1

:try
%* -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>nul
if "%ERRORLEVEL%"=="0" set PY=%*
exit /b 0
