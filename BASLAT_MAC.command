#!/bin/bash
set -e
cd "$(dirname "$0")"

PYTHON_LAUNCHER=""
for candidate in python3.12 python3.11 python3.10 python3 python; do
  if command -v "$candidate" >/dev/null 2>&1 &&
    "$candidate" -c 'import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] < (3, 13) else 1)'
  then
    PYTHON_LAUNCHER="$candidate"
    break
  fi
done

if [ -z "$PYTHON_LAUNCHER" ]; then
  echo "Python 3 bulunamadı. Python 3.10, 3.11 veya 3.12 kurup tekrar deneyin."
  read -r -p "Kapatmak için Enter tuşuna basın..."
  exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
  echo "İlk kurulum hazırlanıyor..."
  "$PYTHON_LAUNCHER" -m venv .venv
fi

if [ ! -f ".venv/.damper-v63-ready" ]; then
  echo "Gerekli paketler kuruluyor. Bu işlem ilk açılışta birkaç dakika sürebilir..."
  ".venv/bin/python" -m pip install --upgrade pip
  ".venv/bin/python" -m pip install -r requirements.txt
  ".venv/bin/python" -c "from pathlib import Path; Path('.venv/.damper-v63-ready').touch()"
fi

(sleep 2; open "http://127.0.0.1:8000/") &
exec ".venv/bin/python" web_server.py
