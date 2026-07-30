@echo off
rem Taslak poligonlari gorsel + QA triaj eder, onizleme ve raporu acar.
setlocal
cd /d "%~dp0"

set "ETIKET_KLASORU=%~1"
if "%ETIKET_KLASORU%"=="" set "ETIKET_KLASORU=etiketleme_yeni"

if not exist ".venv-train\Scripts\python.exe" (
    echo HATA: .venv-train bulunamadi. Once KURULUM_EGITIM.cmd calistirin.
    pause
    exit /b 1
)
".venv-train\Scripts\python.exe" incele.py --kaynak "%ETIKET_KLASORU%"
if errorlevel 1 (
    echo.
    echo incele.py hata verdi.
    pause
    exit /b 1
)
start "" "%~dp0%ETIKET_KLASORU%\_onizleme"
start "" "%~dp0%ETIKET_KLASORU%\_inceleme_raporu.md"
