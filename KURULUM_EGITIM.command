#!/bin/bash
# macOS: egitim / toplu cikarim ortamini (.venv-train) kurar.
# Uygulamayi sadece CALISTIRMAK icin buna gerek YOK: BASLAT_MAC.command yeterli.
set -e
cd "$(dirname "$0")"

PYTHON_LAUNCHER=""
for candidate in python3.12 python3.11 python3.10 python3; do
  if command -v "$candidate" >/dev/null 2>&1 &&
    "$candidate" -c 'import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] < (3, 13) else 1)'
  then
    PYTHON_LAUNCHER="$candidate"
    break
  fi
done

if [ -z "$PYTHON_LAUNCHER" ]; then
  echo "Python 3.10 / 3.11 / 3.12 bulunamadı."
  echo "python.org/downloads adresinden kurup tekrar deneyin."
  read -r -p "Kapatmak için Enter..."
  exit 1
fi

if [ ! -x ".venv-train/bin/python" ]; then
  echo "Sanal ortam oluşturuluyor ($PYTHON_LAUNCHER)..."
  "$PYTHON_LAUNCHER" -m venv .venv-train
fi

echo "Paketler kuruluyor (ilk seferde birkaç GB indirilir, sabırlı olun)..."
".venv-train/bin/python" -m pip install --upgrade pip
".venv-train/bin/python" -m pip install -r requirements-egitim.txt

echo
echo "--- Ortam doğrulanıyor ---"
".venv-train/bin/python" - <<'PY'
import platform
import torch
import ultralytics

print("makine     :", platform.machine())
print("torch      :", torch.__version__)
print("ultralytics:", ultralytics.__version__)
mps = getattr(torch.backends, "mps", None)
if mps is not None and mps.is_available():
    print("hızlandırma: Apple Silicon GPU (mps) KULLANILABİLİR")
elif torch.cuda.is_available():
    print("hızlandırma: NVIDIA CUDA")
else:
    print("hızlandırma: YOK — eğitim CPU'da çok yavaş olur")
PY

echo
echo "Kurulum tamam. Örnek kullanım:"
echo "   .venv-train/bin/python infer.py \"GORUNTU_KLASORU\""
echo "   .venv-train/bin/python train_seg.py --data-dir veri --epochs 10"
echo
echo "Not: Apple Silicon'da eğitim otomatik olarak 'mps' cihazını kullanır."
echo "Önce küçük --epochs ile deneyip süreyi ölçün."
read -r -p "Kapatmak için Enter..."
