#!/bin/bash
# macOS: taslak poligonlari labelme ile acar (gerekirse ortami kurar).
# Kullanim:  ./ETIKETLE.command  [ETIKET_KLASORU]
set -e
cd "$(dirname "$0")"

ETIKET_KLASORU="${1:-etiketleme_yeni}"

if [ ! -d "$ETIKET_KLASORU" ]; then
  echo "HATA: \"$ETIKET_KLASORU\" klasörü yok."
  echo "Önce taslak üretin:"
  echo "   .venv-train/bin/python on_etiket.py --manifest kare_listesi.txt"
  read -r -p "Kapatmak için Enter..."
  exit 1
fi

if [ ! -x ".venv-label/bin/labelme" ]; then
  echo "Etiketleme ortamı kuruluyor, birkaç dakika sürebilir..."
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
    echo "HATA: Python 3.10 / 3.11 / 3.12 bulunamadı."
    read -r -p "Kapatmak için Enter..."
    exit 1
  fi
  "$PYTHON_LAUNCHER" -m venv .venv-label
  ".venv-label/bin/python" -m pip install --upgrade pip
  ".venv-label/bin/python" -m pip install -r requirements-etiketleme.txt
fi

exec ".venv-label/bin/labelme" "$ETIKET_KLASORU" --nodata --autosave
