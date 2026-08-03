@echo off
setlocal
cd /d "%~dp0"

set "PYTHON_LAUNCHER="
for %%V in (3.12 3.11 3.10) do (
  if not defined PYTHON_LAUNCHER (
    py -%%V --version >nul 2>nul
    if not errorlevel 1 set "PYTHON_LAUNCHER=py -%%V"
  )
)

if not defined PYTHON_LAUNCHER (
  python -c "import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] < (3, 13) else 1)" >nul 2>nul
  if not errorlevel 1 set "PYTHON_LAUNCHER=python"
)

if not defined PYTHON_LAUNCHER (
  echo Python 3 bulunamadi. Python 3.10, 3.11 veya 3.12 kurup tekrar deneyin.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Ilk kurulum hazirlaniyor...
  %PYTHON_LAUNCHER% -m venv .venv
  if errorlevel 1 goto :error
)

if not exist ".venv\.damper-v63-ready" (
  echo Gerekli paketler kuruluyor. Bu islem ilk acilista birkac dakika surebilir...
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  if errorlevel 1 goto :error
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto :error
  ".venv\Scripts\python.exe" -c "from pathlib import Path; Path(r'.venv/.damper-v63-ready').touch()"
  if errorlevel 1 goto :error
)

start "" "http://127.0.0.1:8000/"
".venv\Scripts\python.exe" web_server.py
if errorlevel 1 goto :error
exit /b 0

:error
echo.
echo Uygulama baslatilamadi. Yukaridaki hata bilgisini kontrol edin.
pause
exit /b 1
