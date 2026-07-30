"""Mevcut modelin maskelerinden labelme taslak etiketleri uretir (veri buyutme).

Kullanim:
    python on_etiket.py --manifest kare_listesi.txt
    python on_etiket.py --manifest kare_listesi.txt --kurasyon MEVCUT_VERI/images

--manifest: her satirinda bir goruntu yolu bulunan metin dosyasi
    (sec_negatif.py boyle bir liste uretir).
--kurasyon: verilirse, bu klasorun train/val/test alt klasorlerinde ZATEN
    bulunan kareler atlanir; ayni kare iki kez etiketlenmez.

Ayni dakikadan yalnizca 1 kare secilir (cesitlilik icin). Secilen her kare
icin modelin maskesinin konturu poligona cevrilip labelme JSON'u olarak
goruntunun yanina yazilir. Etiketci labelme ile acip poligonu duzeltir ve
`reviewed` isaretler; sonra kareler veri setine katilir.

Taslaklar "AUTO DRAFT" olarak isaretlenir — insan kontrolu sarttir.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import shutil
import sys

MIN_MARGIN = 40.0
APPROX_EPS = 2.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Model maskelerinden labelme taslak etiketi uretir."
    )
    parser.add_argument("--manifest", type=Path, required=True,
                        help="Her satirinda bir goruntu yolu olan liste dosyasi.")
    parser.add_argument("--kurasyon", type=Path, default=None,
                        help="train/val/test iceren mevcut veri klasoru; "
                             "buradaki kareler atlanir.")
    parser.add_argument("--model", default="weights/dumper_seg_cam6_v6.pt",
                        help="Taslak uretecek segmentasyon modeli.")
    parser.add_argument("--cikti", type=Path, default=Path("etiketleme_yeni"),
                        help="Taslaklarin yazilacagi klasor.")
    return parser


def minute_key(stem: str) -> str:
    match = re.search(r"(\d{8})_(\d{4})", stem)
    return match.group(0) if match else stem


def main() -> int:
    args = build_parser().parse_args()
    try:
        import cv2
        import numpy as np
        from ultralytics import YOLO
    except ImportError as exc:
        sys.exit(f"HATA: eksik paket ({exc}); egitim ortamiyla calistirin")

    curated: set[str] = set()
    if args.kurasyon is not None:
        if not args.kurasyon.is_dir():
            sys.exit(f"HATA: kurasyon klasoru yok: {args.kurasyon}")
        for split in ("train", "val", "test"):
            split_dir = args.kurasyon / split
            if split_dir.is_dir():
                curated.update(p.stem for p in split_dir.iterdir())
        print(f"Kurasyonlu sette {len(curated)} kare var, bunlar atlanacak.")

    if not args.manifest.is_file():
        sys.exit(f"HATA: manifest dosyasi yok: {args.manifest}")
    frames = []
    for line in args.manifest.read_text(encoding="utf-8").splitlines():
        path = Path(line.strip())
        if path.stem and path.stem not in curated and path.is_file():
            frames.append(path)
    if not frames:
        sys.exit("HATA: manifest'te islenecek gecerli goruntu yolu yok.")

    per_minute: dict[str, list[Path]] = defaultdict(list)
    for path in frames:
        per_minute[minute_key(path.stem)].append(path)
    selected = [group[0] for group in sorted(per_minute.values())]
    print(f"Aday: {len(frames)} kare -> dakika basina 1 = {len(selected)}")

    out_dir = args.cikti
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)
    written = skipped = 0
    for index, src in enumerate(selected, start=1):
        result = model.predict(str(src), imgsz=960, conf=0.25,
                               retina_masks=True, verbose=False)[0]
        height, width = result.orig_shape
        best = None
        if result.masks is not None:
            for mask, box in zip(result.masks.data.cpu().numpy(),
                                 result.boxes.xyxy.cpu().numpy()):
                x1, y1, x2, y2 = box
                margin = min(x1, y1, width - x2, height - y2)
                area = (x2 - x1) * (y2 - y1)
                if margin >= MIN_MARGIN and (best is None or area > best[1]):
                    best = (mask, area)
        if best is None:
            skipped += 1
            continue
        binary = (cv2.resize(best[0], (width, height)) > 0.5).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            skipped += 1
            continue
        contour = max(contours, key=cv2.contourArea)
        poly = cv2.approxPolyDP(contour, APPROX_EPS, True).reshape(-1, 2)
        if len(poly) < 4:
            skipped += 1
            continue

        shutil.copy2(src, out_dir / src.name)
        annotation = {
            "version": "5.11.4",
            "flags": {"reviewed": False, "negative": False,
                      "needs_polygon": False},
            "shapes": [{
                "label": "damper_open_load",
                "points": [[float(x), float(y)] for x, y in poly],
                "group_id": None,
                "description": "AUTO DRAFT - human review required",
                "shape_type": "polygon",
                "flags": {},
            }],
            "imagePath": src.name,
            "imageData": None,
            "imageHeight": int(height),
            "imageWidth": int(width),
        }
        (out_dir / f"{src.stem}.json").write_text(
            json.dumps(annotation, indent=2), encoding="utf-8"
        )
        written += 1
        if index % 50 == 0:
            print(f"  {index}/{len(selected)}...")

    print(f"\nYazildi: {written} taslak -> {out_dir}/")
    print(f"Atlandi (tespit yok / kenara yakin / bozuk kontur): {skipped}")
    print("\nSonraki adim: labelme ile klasoru acin, poligonlari duzeltip")
    print("kaydedin. Kasa AGZINI (duvar ustu ic kenar) izleyin, kose kesmeyin.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
