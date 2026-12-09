@echo off
REM Single-shot installer for Local dictation (Windows).
REM Double-click this file. It installs Python if needed, creates the private
REM Python environment, installs the speech packages, and optionally hooks the
REM app to start at logon. Safe to run more than once.
setlocal
set "APP_DIR=%~dp0"

echo Local dictation - full install
echo.
echo App folder: %APP_DIR%
echo.

REM ---- 1. Find (or install) Python ---------------------------------------
set "PY="
where py >nul 2>nul
if not errorlevel 1 set "PY=py"
if not defined PY (
    where python >nul 2>nul
    if not errorlevel 1 set "PY=python"
)
if not defined PY (
    echo Python was not found. Trying to install Python 3.12 with winget...
    echo.
    where winget >nul 2>nul
    if errorlevel 1 (
        echo winget is not available on this machine.
        echo Install Python manually from https://www.python.org/downloads/
        echo On the first installer screen tick "Add python.exe to PATH".
        echo Then run install.cmd again.
        pause
        exit /b 1
    )
    winget install --id Python.Python.3.12 -e --accept-source-agreements --accept-package-agreements
    if errorlevel 1 (
        echo Python installation failed. Install it manually from
        echo https://www.python.org/downloads/ and tick "Add python.exe to PATH".
        echo Then run install.cmd again.
        pause
        exit /b 1
    )
    set "PATH=%LocalAppData%\Programs\Python\Python312;%LocalAppData%\Programs\Python\Python312\Scripts;%PATH%"
    where python >nul 2>nul
    if not errorlevel 1 set "PY=python"
    if not defined PY (
        echo Python was installed but is not on PATH yet.
        echo Open a new window and run install.cmd again.
        pause
        exit /b 1
    )
)
echo Found Python (%PY%).
echo.

REM ---- 2. Create venv + install packages ----------------------------------
if exist "%APP_DIR%.venv\Scripts\python.exe" (
    "%APP_DIR%.venv\Scripts\python.exe" -c "import faster_whisper, pywhispercpp, sounddevice, numpy" >nul 2>nul
    if not errorlevel 1 goto deps_ok
)
echo Creating or updating the private Python environment...
"%PY%" -m venv "%APP_DIR%.venv"
if errorlevel 1 goto venvfail
"%APP_DIR%.venv\Scripts\python.exe" -m pip install --disable-pip-version-check --upgrade pip
"%APP_DIR%.venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r "%APP_DIR%requirements.txt"
if errorlevel 1 goto pipfail

:deps_ok
echo Python packages are installed.
echo.

REM ---- 3. Prefetch the small VAD model, best effort -----------------------
"%APP_DIR%.venv\Scripts\python.exe" -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='ggml-org/silero-v5.1.2', filename='ggml-silero-v5.1.2.bin')" >nul 2>&1

REM ---- 4. Optional: start at logon --------------------------------------
choice /c YN /n /m "Start dictation automatically at every Windows logon? Y/N: "
if errorlevel 2 goto skip_startup
if exist "%APP_DIR%add-to-startup.vbs" (
    wscript.exe "%APP_DIR%add-to-startup.vbs"
)
:skip_startup
echo.

echo Install complete.
echo.
echo NEXT: double-click start.cmd to begin dictating.
echo.
pause
exit /b 0

:venvfail
echo Creating the Python environment failed.
pause
exit /b 1

:pipfail
echo Installing Python packages failed.
pause
exit /b 1