"""Etiket taslaklarini toplu 'reviewed' isaretler (insan-dongude hizlandirma).

incele.py ile gorsel triaj yaptiktan sonra, iyi gorunen kareleri tek tek
labelme'de acmadan onaylamak icin. HICBIR poligonu degistirmez; sadece
`flags.reviewed` alanini gunceller. Boylece etiket_cevir.py o kareleri
veri setine alir.

Kullanim:
    .venv-train\\Scripts\\python onayla.py --temiz          # yapisal temizleri onayla
    python onayla.py --kare cam6_.._373 cam6_.._156        # belirtilenleri onayla
    python onayla.py --liste onaylananlar.txt              # dosyadaki stem'leri onayla
    python onayla.py --geri --kare cam6_.._373             # onayi geri al (reviewed=false)
    python onayla.py --durum                               # sadece sayim, degisiklik yok

Varsayilan (arguman yok) = --durum. Kor toplu onay yapmaz.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from incele import SRC, qa


def load(jp: Path) -> dict | None:
    try:
        return json.loads(jp.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def set_reviewed(jp: Path, data: dict, value: bool) -> bool:
    flags = data.setdefault("flags", {})
    if flags.get("reviewed") is value:
        return False
    flags["reviewed"] = value
    jp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--temiz", action="store_true",
                        help="incele.py'ye gore yapisal temiz (atipik olmayan) kareler")
    parser.add_argument("--kare", nargs="+", default=[],
                        help="belirli stem'ler (uzantisiz)")
    parser.add_argument("--liste", type=Path,
                        help="her satirda bir stem olan dosya")
    parser.add_argument("--geri", action="store_true",
                        help="reviewed=false yap (onayi geri al)")
    parser.add_argument("--durum", action="store_true",
                        help="sadece sayim goster, dosya yazma")
    args = parser.parse_args()

    if not SRC.is_dir():
        sys.exit(f"HATA: {SRC} yok")

    jsons = {jp.stem: jp for jp in sorted(SRC.glob("*.json"))}
    total = len(jsons)
    reviewed_now = sum(
        1 for jp in jsons.values()
        if (load(jp) or {}).get("flags", {}).get("reviewed") is True
    )

    no_action = args.durum or not (args.temiz or args.kare or args.liste)
    if no_action:
        print(f"Toplam: {total}  |  reviewed=true: {reviewed_now}  "
              f"|  bekleyen: {total - reviewed_now}")
        if not args.durum:
            print("Degisiklik icin: --temiz / --kare <stem...> / --liste <dosya>")
        return 0

    # hedef stem kumesi
    targets: set[str] = set()
    if args.kare:
        targets |= set(args.kare)
    if args.liste:
        for line in args.liste.read_text(encoding="utf-8").splitlines():
            stem = line.strip()
            if stem:
                targets.add(Path(stem).stem)
    if args.temiz:
        try:
            import cv2
            import numpy as np
        except ImportError as exc:
            sys.exit(f"HATA: --temiz icin cv2/numpy gerek ({exc}); .venv-train kullan")
        for stem, jp in jsons.items():
            data = load(jp)
            if not data:
                continue
            info = qa(data, np, cv2)
            if not info["reasons"] and info["n_shapes"] >= 1 and not info["negative"]:
                targets.add(stem)

    unknown = sorted(t for t in targets if t not in jsons)
    if unknown:
        print(f"UYARI: bulunamayan {len(unknown)} stem atlaniyor: "
              f"{', '.join(unknown[:5])}{'...' if len(unknown) > 5 else ''}")

    value = not args.geri
    changed = 0
    for stem in sorted(targets):
        jp = jsons.get(stem)
        if not jp:
            continue
        data = load(jp)
        if not data:
            continue
        if set_reviewed(jp, data, value):
            changed += 1

    fiil = "geri alindi" if args.geri else "onaylandi"
    print(f"{changed} kare {fiil} (reviewed={value}).")
    reviewed_after = reviewed_now + (changed if value else -changed)
    print(f"Toplam reviewed=true: ~{reviewed_after}/{total}")
    print("Sonraki adim: .venv-train\\Scripts\\python etiket_cevir.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
