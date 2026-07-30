"""Ham kamera karelerinden background (negatif) egitim ornekleri secer.

Kullanim:
    python sec_negatif.py --source "..\\Cam6 - Yeni" --out negatif_aday

Her kareyi mevcut modelle tarar ve uc sinifa ayirir:
  bos    -> hic damper tespiti yok (bos platform / kamyon yok)
  kirpik -> tespit var ama sinir kutusu goruntu kenarina yapisik
            (kamyon kadraja girerken/cikarken)
  tam    -> kadraja tam oturan damper tespiti var; bu kareler NEGATIF
            OLAMAZ (etiketsiz eklenirse modele damperi yok saymayi
            ogretir) - ileride etiketlenecek pozitif adayi olarak ayrilir

"bos" ve "kirpik" kareler background adayidir; ayni dakikadan en fazla
--per-minute kare alinarak seyreltilir ve --out altina kopyalanir.
Egitime eklemeden once gozle kontrol edilmelidir.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import re
import shutil
import sys

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TIMESTAMP_RE = re.compile(r"(\d{8})_(\d{4})")  # YYYYMMDD_HHMM


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Background kare secimi")
    parser.add_argument("--source", type=Path, required=True,
                        help="Ham .jpg karelerin klasoru")
    parser.add_argument("--out", type=Path, default=Path("negatif_aday"),
                        help="Secilen karelerin kopyalanacagi klasor")
    parser.add_argument("--model", default="weights/dumper_seg_cam6_v6.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.10,
                        help="Bu esigin ustunde hic tespit yoksa kare 'bos'")
    parser.add_argument("--margin", type=float, default=6.0,
                        help="Kutunun kenara bu kadar px'ten fazla yaklasmasi "
                             "kareyi 'kirpik' yapar")
    parser.add_argument("--per-minute", type=int, default=2,
                        help="Ayni dakikadan en fazla kac negatif alinacagi")
    return parser


def minute_key(path: Path) -> str:
    match = TIMESTAMP_RE.search(path.stem)
    return match.group(0) if match else path.stem


def main() -> int:
    args = build_parser().parse_args()
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("HATA: 'pip install ultralytics' calistirin")

    images = sorted(
        p for p in args.source.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        sys.exit(f"HATA: {args.source} icinde goruntu yok")

    model = YOLO(args.model)
    classified: dict[str, list[Path]] = {"bos": [], "kirpik": [], "tam": []}

    for index, image_path in enumerate(images, start=1):
        result = model.predict(
            source=str(image_path), imgsz=args.imgsz, conf=args.conf,
            verbose=False,
        )[0]
        height, width = result.orig_shape
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            classified["bos"].append(image_path)
        else:
            has_full = False
            for x1, y1, x2, y2 in boxes.xyxy.cpu().numpy():
                margin = min(x1, y1, width - x2, height - y2)
                if margin >= args.margin:
                    has_full = True
                    break
            classified["tam" if has_full else "kirpik"].append(image_path)
        if index % 100 == 0:
            print(f"  {index}/{len(images)} kare tarandi...")

    print(f"\nTarama bitti: {len(images)} kare")
    for name in ("bos", "kirpik", "tam"):
        print(f"  {name}: {len(classified[name])}")

    # Ayni dakikadan gelen ardisik kareler neredeyse ayni goruntudur;
    # dakika basina sinirlayarak ceşitliligi koru.
    for name in ("bos", "kirpik"):
        per_minute: dict[str, list[Path]] = defaultdict(list)
        for path in classified[name]:
            per_minute[minute_key(path)].append(path)
        selected = [
            path
            for group in per_minute.values()
            for path in group[: args.per_minute]
        ]
        target = args.out / name
        target.mkdir(parents=True, exist_ok=True)
        for path in selected:
            shutil.copy2(path, target / path.name)
        print(f"Secildi -> {target}: {len(selected)} kare")

    # Tam gorunur damperli kareler ileride etiketlenebilecek pozitif
    # adaylari; listeleri kaydet, kopyalama yapma.
    manifest = args.out / "tam_gorunur_pozitif_adaylari.txt"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        "\n".join(str(p) for p in classified["tam"]), encoding="utf-8"
    )
    print(f"Pozitif adaylari listesi: {manifest} ({len(classified['tam'])} kare)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
