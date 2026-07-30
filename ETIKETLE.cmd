@echo off
rem Etiketleme: taslak poligonlari labelme ile acar (gerekirse ortami kurar).
setlocal
cd /d "%~dp0"

set "ETIKET_KLASORU=%~1"
if "%ETIKET_KLASORU%"=="" set "ETIKET_KLASORU=etiketleme_yeni"

if not exist "%ETIKET_KLASORU%" (
    echo HATA: "%ETIKET_KLASORU%" klasoru yok.
    echo Once taslak uretin:
    echo    .venv-train\Scripts\python on_etiket.py --manifest kare_listesi.txt
    echo Ya da klasor adini parametre olarak verin:  ETIKETLE.cmd KLASOR_ADI
    pause
    exit /b 1
)

if not exist ".venv-label\Scripts\labelme.exe" (
    echo Etiketleme ortami kuruluyor, birkac dakika surebilir...
    py -3.11 -m venv .venv-label
    if errorlevel 1 (
        echo HATA: Python 3.11 bulunamadi. python.org/downloads adresinden kurun.
        pause
        exit /b 1
    )
    ".venv-label\Scripts\python.exe" -m pip install --upgrade pip
    ".venv-label\Scripts\python.exe" -m pip install -r requirements-etiketleme.txt
    if errorlevel 1 (
        echo HATA: labelme kurulamadi.
        pause
        exit /b 1
    )
)

start "" ".venv-label\Scripts\labelme.exe" "%~dp0%ETIKET_KLASORU%" --nodata --autosave
