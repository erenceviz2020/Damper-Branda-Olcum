"""Duzeltilmis labelme etiketlerini YOLO-seg formatina cevirip veri setine ekler.

Kullanim:
    python etiket_cevir.py                # yalniz reviewed=true olanlar
    python etiket_cevir.py --hepsi        # reviewed bakma, tum JSON'lar

Etiket klasorundeki labelme JSON'larini okur, poligonu normalize YOLO-seg
satirina cevirir ve kareyi dakika grubuna gore %85 train / %15 val olarak
veri klasoru altina kopyalar (ayni dakikanin kareleri ayni bolmeye gider,
sizinti olmaz). Var olan dosyalar atlanir; script tekrar tekrar calistirilabilir.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import shutil
import sys

VAL_RATIO = 0.15
SEED = 42


def minute_key(stem: str) -> str:
    match = re.search(r"(\d{8})_(\d{4})", stem)
    return match.group(0) if match else stem


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hepsi", action="store_true",
                        help="reviewed bayragina bakmadan tum JSON'lari al")
    parser.add_argument("--kaynak", type=Path, default=Path("etiketleme_yeni"),
                        help="labelme JSON'larinin bulundugu klasor")
    parser.add_argument("--veri", type=Path, default=Path("veri"),
                        help="YOLO veri setinin olusturulacagi klasor")
    args = parser.parse_args()
    SRC, VERI = args.kaynak, args.veri

    if not SRC.is_dir():
        sys.exit(f"HATA: {SRC} yok — once on_etiket.py calistirin")
    for split in ("train", "val"):
        (VERI / "images" / split).mkdir(parents=True, exist_ok=True)
        (VERI / "labels" / split).mkdir(parents=True, exist_ok=True)

    ready = []
    bekleyen = 0
    for jp in sorted(SRC.glob("*.json")):
        data = json.loads(jp.read_text(encoding="utf-8"))
        if not args.hepsi and data.get("flags", {}).get("reviewed") is not True:
            bekleyen += 1
            continue
        if not data.get("shapes"):
            continue
        ready.append((jp, data))
    print(f"Hazir etiket: {len(ready)}  (reviewed bekleyen: {bekleyen})")
    if not ready:
        print("Eklenecek bir sey yok. labelme'de poligonu duzeltip")
        print("File > Save sonrasi flags.reviewed'i true yapin,")
        print("ya da --hepsi ile tum taslaklari alin (onerilmez).")
        return 0

    minutes = sorted({minute_key(jp.stem) for jp, _ in ready})
    rng = random.Random(SEED)
    rng.shuffle(minutes)
    val_minutes = set(minutes[: max(1, int(len(minutes) * VAL_RATIO))])

    added = {"train": 0, "val": 0}
    skipped = 0
    for jp, data in ready:
        split = "val" if minute_key(jp.stem) in val_minutes else "train"
        img_src = SRC / data["imagePath"]
        img_dst = VERI / "images" / split / img_src.name
        lbl_dst = VERI / "labels" / split / f"{jp.stem}.txt"
        if img_dst.exists() or lbl_dst.exists():
            skipped += 1
            continue
        width = float(data["imageWidth"])
        height = float(data["imageHeight"])
        lines = []
        for shape in data["shapes"]:
            if shape.get("shape_type") != "polygon":
                continue
            coords = []
            for x, y in shape["points"]:
                coords.append(min(max(x / width, 0.0), 1.0))
                coords.append(min(max(y / height, 0.0), 1.0))
            if len(coords) >= 8:
                lines.append("0 " + " ".join(f"{c:.8f}" for c in coords))
        if not lines:
            skipped += 1
            continue
        shutil.copy2(img_src, img_dst)
        lbl_dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
        added[split] += 1

    print(f"Eklendi: train +{added['train']}  val +{added['val']}"
          f"  (atlanan/mevcut: {skipped})")
    for split in ("train", "val"):
        imgs = len(list((VERI / "images" / split).glob("*")))
        lbls = len(list((VERI / "labels" / split).glob("*.txt")))
        print(f"  {split}: {imgs} goruntu ({lbls} pozitif)")
    print(f"\nSonraki adim: python train_seg.py --data-dir {VERI}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
