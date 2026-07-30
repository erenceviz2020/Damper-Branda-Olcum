#!/bin/bash
# macOS: taslak poligonlari gorsel + QA triaj eder, onizleme ve raporu acar.
# Kullanim:  ./INCELE.command  [ETIKET_KLASORU]
set -e
cd "$(dirname "$0")"

ETIKET_KLASORU="${1:-etiketleme_yeni}"

if [ ! -x ".venv-train/bin/python" ]; then
  echo "HATA: .venv-train yok. Önce KURULUM_EGITIM.command çalıştırın."
  read -r -p "Kapatmak için Enter..."
  exit 1
fi

".venv-train/bin/python" incele.py --kaynak "$ETIKET_KLASORU"

open "$ETIKET_KLASORU/_onizleme" 2>/dev/null || true
open "$ETIKET_KLASORU/_inceleme_raporu.md" 2>/dev/null || true
