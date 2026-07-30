@echo off
rem Egitim / toplu cikarim ortamini (.venv-train) kurar.
rem Uygulamayi sadece CALISTIRMAK icin buna gerek YOK: BASLAT_WINDOWS.cmd yeterlidir.
setlocal
cd /d "%~dp0"

if exist ".venv-train\Scripts\python.exe" (
    echo .venv-train zaten kurulu. Yeniden kurmak icin klasoru silin.
    goto :dogrula
)

echo Python 3.11 araniyor...
py -3.11 --version >nul 2>nul
if errorlevel 1 (
    echo HATA: Python 3.11 bulunamadi. python.org/downloads adresinden kurun.
    pause
    exit /b 1
)

echo Sanal ortam olusturuluyor...
py -3.11 -m venv .venv-train
if errorlevel 1 goto :hata
".venv-train\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :hata

echo.
echo NVIDIA ekran karti var mi? GPU'lu kurulum egitimi ~50 kat hizlandirir.
choice /c EH /n /m "GPU'lu (CUDA 12.8) kurulum yapilsin mi? [E]vet / [H]ayir: "
if errorlevel 2 goto :cpu

echo GPU (CUDA 12.8) torch kuruluyor, ~3 GB indirilecek...
".venv-train\Scripts\python.exe" -m pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision
if errorlevel 1 goto :hata
goto :ortak

:cpu
echo CPU torch kuruluyor...

:ortak
".venv-train\Scripts\python.exe" -m pip install -r requirements-egitim.txt
if errorlevel 1 goto :hata

:dogrula
echo.
echo --- Ortam dogrulaniyor ---
".venv-train\Scripts\python.exe" -c "import torch, ultralytics; print('torch', torch.__version__); print('CUDA kullanilabilir:', torch.cuda.is_available()); print('ultralytics', ultralytics.__version__)"
echo.
echo Kurulum tamam. Ornek kullanim:
echo    .venv-train\Scripts\python infer.py "GORUNTU_KLASORU"
echo    .venv-train\Scripts\python train_seg.py --data-dir veri
pause
exit /b 0

:hata
echo.
echo Kurulum basarisiz. Yukaridaki hatayi kontrol edin.
pause
exit /b 1
