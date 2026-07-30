"""infer.py toplu ortme sonucunu QA eder: kontak sayfalari + ret analizi.

reports/summary.json'i okur; kabul edilen (ortulmus) '_after' ciktilarindan ve
reddedilen orijinallerden (sebep basligiyla) kontak sayfalari uretir. Amac:
810 kareyi tek tek acmadan, ortmenin kusursuzlugunu gozle taramak ve
TAM-GORUNUR olup yanlislikla reddedilmis (gercek kacirma) kareleri yakalamak.

Kullanim:
    .venv-train\\Scripts\\python ort_qa.py
Cikti: outputs/_qa/kabul_XX.jpg , ret_<sebep>_XX.jpg , _ozet.md
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPORT = Path("reports/summary.json")
OUT = Path("outputs/_qa")
COLS, ROWS = 4, 3
PER_PAGE = COLS * ROWS
TILE_W, IMG_H, TILE_H = 480, 270, 300


def load_items():
    data = json.loads(REPORT.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    for key in ("results", "items", "frames"):
        if isinstance(data.get(key), list):
            return data[key]
    sys.exit("HATA: summary.json beklenen listeyi icermiyor")


def tile(cv2, np, img_path, caption, border=None):
    t = np.full((TILE_H, TILE_W, 3), 28, dtype=np.uint8)
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR) if img_path and Path(img_path).exists() else None
    if img is not None:
        thumb = cv2.resize(img, (TILE_W, IMG_H), interpolation=cv2.INTER_AREA)
        if border is not None:
            cv2.rectangle(thumb, (0, 0), (TILE_W - 1, IMG_H - 1), border, 3)
        t[:IMG_H] = thumb
    else:
        cv2.putText(t, "GORUNTU YOK", (10, IMG_H // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(t, caption[:66], (5, IMG_H + 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.40, (235, 235, 235), 1, cv2.LINE_AA)
    return t


def sheets(cv2, np, tiles, prefix):
    n = 0
    for page, off in enumerate(range(0, len(tiles), PER_PAGE), start=1):
        chunk = tiles[off:off + PER_PAGE]
        canvas = np.full((TILE_H * ROWS, TILE_W * COLS, 3), 20, dtype=np.uint8)
        for i, t in enumerate(chunk):
            r, c = divmod(i, COLS)
            canvas[r * TILE_H:(r + 1) * TILE_H, c * TILE_W:(c + 1) * TILE_W] = t
        cv2.imwrite(str(OUT / f"{prefix}_{page:02d}.jpg"), canvas,
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        n += 1
    return n


def main() -> int:
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        sys.exit(f"HATA: eksik paket ({exc})")
    if not REPORT.is_file():
        sys.exit(f"HATA: {REPORT} yok — once infer.py calistir")

    items = load_items()
    OUT.mkdir(parents=True, exist_ok=True)

    accepted, rejected = [], []
    for it in items:
        stem = Path(it.get("source", "")).stem
        if it.get("status") == "accepted":
            after = it.get("output_path") or it.get("after_path")
            accepted.append((stem, after))
        else:
            rejected.append((stem, it.get("reason", "?"),
                             it.get("failed_original_path")))

    # kabul edilen ortulmus kontak sayfalari (yesil cerceve)
    acc_tiles = [tile(cv2, np, p, f"{s}  ORTULDU", (60, 200, 40))
                 for s, p in accepted]
    n_acc = sheets(cv2, np, acc_tiles, "kabul")

    # reddedilenler: sebebe gore grupla (kirmizi cerceve)
    from collections import defaultdict
    by_reason = defaultdict(list)
    for s, reason, orig in rejected:
        by_reason[reason].append((s, orig))
    n_rej = 0
    for reason, lst in by_reason.items():
        safe = reason.replace("/", "_")[:24]
        tiles_r = [tile(cv2, np, orig, f"{s}  [{reason}]", (0, 0, 255))
                   for s, orig in lst]
        n_rej += sheets(cv2, np, tiles_r, f"ret_{safe}")

    lines = [
        "# Toplu Ortme QA Ozeti", "",
        f"- Toplam kare: **{len(items)}**",
        f"- Ortuldu (kabul): **{len(accepted)}**",
        f"- Reddedildi: **{len(rejected)}**",
        "", "## Ret sebepleri", "",
        "| sebep | adet |", "|---|---|",
    ]
    for reason, lst in sorted(by_reason.items(), key=lambda kv: -len(kv[1])):
        lines.append(f"| {reason} | {len(lst)} |")
    lines += [
        "", f"Kabul kontak: `_qa/kabul_01..{n_acc:02d}.jpg` — ortme kalitesini tara.",
        "Ret kontak: `_qa/ret_<sebep>_XX.jpg` — TAM-GORUNUR YUKLU olup burada",
        "cikan kare = gercek kacirma (duzeltilmeli). Kirpik/bos/girmekte = dogru ret.",
    ]
    (OUT / "_ozet.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Kabul: {len(accepted)} ({n_acc} sayfa)  Ret: {len(rejected)} ({n_rej} sayfa)")
    print(f"Ozet: {OUT / '_ozet.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
