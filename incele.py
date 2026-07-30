"""Etiket incelemesi: AUTO-DRAFT poligonlarini gorsel + QA triaj eder.

Kullanim:
    python incele.py                          # varsayilan: etiketleme_yeni/
    python incele.py --kaynak ETIKET_KLASORU

Kaynak klasordeki `*.json` taslak poligonlarini okur; her kare icin:
  * poligonu frame ustune cizer     -> <kaynak>/_onizleme/<stem>.png
  * 12'lik contact-sheet sayfalari  -> <kaynak>/_onizleme/contact_XX.jpg
  * QA bayraklari cikarir (az nokta / kucuk-buyuk alan / kenara yakin / dejenere)
  * rapor yazar -> <kaynak>/_inceleme_raporu.md ve .csv  (en kotu once)

Amac: taslaklari labelme'de korlemesine acmak yerine, sadece ISARETLI olanlari
elle duzeltmek; TEMIZ olanlari hizla onaylamak (bkz. onayla.py).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

# Varsayilan etiket klasoru. main() --kaynak verilirse bunlari yeniden baglar;
# onayla.py bu modulu import ettigi icin arguman ayristirmasi import
# zamaninda YAPILMAZ.
SRC = Path("etiketleme_yeni")
OUT = SRC / "_onizleme"

# QA esikleri
MIN_POINTS = 6           # bundan az nokta -> kaba poligon
MAX_POINTS = 42          # bundan cok nokta -> jagged/basamakli kontur, sadelestir
MIN_MARGIN = 40.0        # kenara pay (px); on_etiket.py ile ayni
SMALL_AREA_FRAC = 0.01   # frame alaninin altinda -> cok kucuk
BIG_AREA_FRAC = 0.60     # ustunde -> cok buyuk
REL_LOW = 0.40           # medyanin altinda bu oranda -> aykiri kucuk
REL_HIGH = 2.50          # medyanin ustunde bu oranda -> aykiri buyuk
SOLIDITY_MIN = 0.90      # alan/dısbukey-zarf; altinda -> girintili/oklüzyon

# contact-sheet tile boyutlari
TILE_W, IMAGE_H, TILE_H = 480, 270, 306
COLS, ROWS = 4, 3
PER_PAGE = COLS * ROWS
PREVIEW_MAX_W = 1280     # tekil onizleme en fazla bu genislikte


def polygons(data: dict) -> list:
    out = []
    for shape in data.get("shapes") or []:
        if shape.get("shape_type") != "polygon":
            continue
        pts = shape.get("points") or []
        if len(pts) >= 3:
            out.append(pts)
    return out


def qa(data: dict, np, cv2) -> dict:
    """Bir kare icin metrik + bayrak sozlugu dondurur."""
    w = float(data.get("imageWidth") or 1)
    h = float(data.get("imageHeight") or 1)
    polys = polygons(data)
    flags = list(data.get("flags", {}).items())
    reviewed = data.get("flags", {}).get("reviewed") is True
    negative = data.get("flags", {}).get("negative") is True

    reasons: list[str] = []
    n_points = 0
    area_frac = 0.0
    margin = 0.0
    solidity = 1.0

    if negative:
        # negatif kare: poligon olmamali; varsa isaretle
        if polys:
            reasons.append("negatif_ama_poligon")
    elif not polys:
        reasons.append("sekil_yok")
    else:
        if len(polys) > 1:
            reasons.append(f"cok_sekil({len(polys)})")
        # en buyuk poligonu ana kabul et
        arrs = [np.asarray(p, dtype=np.float32) for p in polys]
        areas = [cv2.contourArea(a.astype(np.int32)) for a in arrs]
        main = int(np.argmax(areas))
        pts = arrs[main]
        n_points = len(pts)
        area = float(areas[main])
        area_frac = area / (w * h)
        x1, y1 = pts[:, 0].min(), pts[:, 1].min()
        x2, y2 = pts[:, 0].max(), pts[:, 1].max()
        margin = float(min(x1, y1, w - x2, h - y2))
        hull_area = float(cv2.contourArea(cv2.convexHull(pts.astype(np.int32))))
        solidity = (area / hull_area) if hull_area > 1.0 else 1.0

        if n_points < MIN_POINTS:
            reasons.append(f"az_nokta({n_points})")
        elif n_points > MAX_POINTS:
            reasons.append(f"cok_nokta({n_points})")
        if solidity < SOLIDITY_MIN:
            reasons.append(f"girintili({solidity:.2f})")
        if area <= 1.0:
            reasons.append("dejenere")
        elif area_frac < SMALL_AREA_FRAC:
            reasons.append(f"kucuk_alan({area_frac*100:.1f}%)")
        elif area_frac > BIG_AREA_FRAC:
            reasons.append(f"buyuk_alan({area_frac*100:.1f}%)")
        if margin < MIN_MARGIN:
            reasons.append(f"kenar({margin:.0f}px)")

    return {
        "reviewed": reviewed,
        "negative": negative,
        "n_shapes": len(polys),
        "n_points": n_points,
        "area_frac": area_frac,
        "margin": margin,
        "solidity": solidity,
        "reasons": reasons,
    }


def draw_polys(image, data, np, cv2, color):
    """Poligonlari image uzerine (yerinde) cizer; olcek image boyutuna gore."""
    ih, iw = image.shape[:2]
    sx = iw / float(data.get("imageWidth") or iw)
    sy = ih / float(data.get("imageHeight") or ih)
    for pts in polygons(data):
        poly = np.asarray(pts, dtype=np.float32)
        poly[:, 0] *= sx
        poly[:, 1] *= sy
        poly = np.rint(poly).astype(np.int32)
        overlay = image.copy()
        cv2.fillPoly(overlay, [poly], (40, 210, 60))
        image = cv2.addWeighted(overlay, 0.34, image, 0.66, 0)
        cv2.polylines(image, [poly], True, color, 2, cv2.LINE_AA)
        for p in poly:
            cv2.circle(image, tuple(int(v) for v in p), 3, color, -1, cv2.LINE_AA)
    return image


def color_for(info: dict):
    if info["reviewed"]:
        return (0, 220, 255)          # cyan  -> onaylanmis
    if info["reasons"]:
        return (0, 0, 255)            # kirmizi -> isaretli, elle duzelt
    return (60, 210, 40)             # yesil -> temiz, hizli onay


def main() -> int:
    global SRC, OUT
    parser = argparse.ArgumentParser(
        description="Etiket taslaklarini gorsel + QA olarak triaj eder."
    )
    parser.add_argument("--kaynak", type=Path, default=SRC,
                        help="labelme JSON'larinin bulundugu klasor")
    SRC = parser.parse_args().kaynak
    OUT = SRC / "_onizleme"

    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        sys.exit(f"HATA: eksik paket ({exc}); egitim ortamiyla calistirin")

    if not SRC.is_dir():
        sys.exit(f"HATA: {SRC} yok — once on_etiket.py calistirin")

    jsons = sorted(SRC.glob("*.json"))
    if not jsons:
        sys.exit(f"HATA: {SRC} icinde JSON yok")

    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for jp in jsons:
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            records.append({"stem": jp.stem, "info": None, "img": None})
            continue
        info = qa(data, np, cv2)
        records.append({"stem": jp.stem, "info": info, "data": data})

    # alan medyani (rel. aykirilik icin) — pozitif, sekilli karelerden
    fracs = [r["info"]["area_frac"] for r in records
             if r.get("info") and r["info"]["area_frac"] > 0]
    median = float(np.median(fracs)) if fracs else 0.0
    for r in records:
        info = r.get("info")
        if not info or info["negative"] or info["area_frac"] <= 0 or median <= 0:
            continue
        rel = info["area_frac"] / median
        if rel < REL_LOW:
            info["reasons"].append(f"aykiri_kucuk(x{rel:.2f})")
        elif rel > REL_HIGH:
            info["reasons"].append(f"aykiri_buyuk(x{rel:.2f})")

    # tekil onizleme + tile uret
    tiles: list[tuple[str, "np.ndarray"]] = []
    written = 0
    for r in records:
        stem = r["stem"]
        info = r.get("info")
        img_path = SRC / f"{stem}.jpg"
        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR) if img_path.exists() else None
        if image is None or info is None:
            # bozuk/eksik: kirmizi bos tile
            tile = np.full((TILE_H, TILE_W, 3), 28, dtype=np.uint8)
            cv2.putText(tile, f"{stem} | OKUNAMADI", (5, TILE_H - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1, cv2.LINE_AA)
            tiles.append((stem, tile))
            if info is None and r.get("data") is None:
                continue
            continue

        col = color_for(info)
        # tekil onizleme (olcekli)
        ph, pw = image.shape[:2]
        if pw > PREVIEW_MAX_W:
            scale = PREVIEW_MAX_W / pw
            preview = cv2.resize(image, (PREVIEW_MAX_W, int(ph * scale)),
                                 interpolation=cv2.INTER_AREA)
        else:
            preview = image.copy()
        preview = draw_polys(preview, r["data"], np, cv2, col)
        bar = np.full((26, preview.shape[1], 3), 24, dtype=np.uint8)
        cap = (f"{stem} | n={info['n_points']} | alan={info['area_frac']*100:.1f}% "
               f"| pay={info['margin']:.0f}px | R={int(info['reviewed'])} "
               f"| {','.join(info['reasons']) or 'TEMIZ'}")
        cv2.putText(bar, cap, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (235, 235, 235), 1, cv2.LINE_AA)
        preview = np.vstack([preview, bar])
        cv2.imwrite(str(OUT / f"{stem}.png"), preview)
        written += 1

        # contact tile
        thumb = cv2.resize(image, (TILE_W, IMAGE_H), interpolation=cv2.INTER_AREA)
        thumb = draw_polys(thumb, r["data"], np, cv2, col)
        tile = np.full((TILE_H, TILE_W, 3), 28, dtype=np.uint8)
        tile[:IMAGE_H] = thumb
        text = (f"{stem} n={info['n_points']} a={info['area_frac']*100:.0f}% "
                f"R={int(info['reviewed'])} {','.join(info['reasons']) or 'TEMIZ'}")
        cv2.putText(tile, text[:64], (5, IMAGE_H + 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.36, (235, 235, 235), 1, cv2.LINE_AA)
        tiles.append((stem, tile))

    # contact-sheet sayfalari
    sheets = 0
    for page, offset in enumerate(range(0, len(tiles), PER_PAGE), start=1):
        page_tiles = tiles[offset:offset + PER_PAGE]
        canvas = np.full((TILE_H * ROWS, TILE_W * COLS, 3), 22, dtype=np.uint8)
        for idx, (_, tile) in enumerate(page_tiles):
            row, col = divmod(idx, COLS)
            canvas[row * TILE_H:(row + 1) * TILE_H,
                   col * TILE_W:(col + 1) * TILE_W] = tile
        cv2.imwrite(str(OUT / f"contact_{page:02d}.jpg"), canvas,
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        sheets += 1

    # rapor (en kotu once: bayrak sayisi, sonra en jagged/girintili)
    def sort_key(r):
        info = r.get("info")
        if not info:
            return (-99, 0.0)
        return (-len(info["reasons"]), info["solidity"])

    ordered = sorted(records, key=sort_key)
    flagged = [r for r in ordered if r.get("info") and r["info"]["reasons"]]
    clean = [r for r in ordered if r.get("info") and not r["info"]["reasons"]]
    broken = [r for r in ordered if not r.get("info")]

    md = OUT.parent / "_inceleme_raporu.md"
    lines = [
        "# v6 Etiket Inceleme Raporu",
        "",
        f"- Toplam kare: **{len(records)}**",
        f"- Once goz gezdir (atipik kontur): **{len(flagged)}**",
        f"- Yapisal olarak temiz: **{len(clean)}**",
        f"- Okunamayan: **{len(broken)}**",
        f"- Onaylanmis (reviewed): **{sum(1 for r in records if r.get('info') and r['info']['reviewed'])}**",
        f"- Alan medyani: {median*100:.1f}%",
        "",
        "Not: v5 taslaklari yapisal olarak temiz cikti (kopuk/dejenere/kenar/girintili"
        " kare yok). Asagidaki 'atipik' kareler MUTLAKA hatali degil — sadece en yogun"
        " nokta sayisina / en dusuk dısbukeylige sahip olanlar; goz gezdirmen icin one"
        " alindi. Asil karar gorsel: `_onizleme/` PNG'leri ve `contact_XX.jpg` sayfalari.",
        "",
        "Renk: kirmizi=atipik(once bak), yesil=temiz, cyan=onaylanmis.",
        "",
        "## Once goz gezdirilecek kareler (en yogun/atipik kontur)",
        "",
        "| kare | nokta | alan% | pay(px) | solidity | R | sebep |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in flagged:
        i = r["info"]
        lines.append(f"| {r['stem']} | {i['n_points']} | {i['area_frac']*100:.1f} "
                     f"| {i['margin']:.0f} | {i['solidity']:.2f} | {int(i['reviewed'])} "
                     f"| {', '.join(i['reasons'])} |")
    lines += ["", "## Yapisal olarak temiz kareler (solidity dusukten yuksege)", ""]
    lines.append(", ".join(f"{r['stem']}({r['info']['solidity']:.2f})"
                           for r in clean) or "_(yok)_")
    if broken:
        lines += ["", "## Okunamayan", "", ", ".join(r["stem"] for r in broken)]
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    csv_path = OUT.parent / "_inceleme_raporu.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["kare", "durum", "nokta", "alan_frac", "pay_px",
                         "solidity", "reviewed", "sebepler"])
        for r in ordered:
            i = r.get("info")
            if not i:
                writer.writerow([r["stem"], "okunamadi", "", "", "", "", "", ""])
                continue
            durum = "isaretli" if i["reasons"] else "temiz"
            writer.writerow([r["stem"], durum, i["n_points"],
                             f"{i['area_frac']:.5f}", f"{i['margin']:.0f}",
                             f"{i['solidity']:.3f}", int(i["reviewed"]),
                             "|".join(i["reasons"])])

    print(f"Onizleme PNG: {written}  |  contact-sheet: {sheets}  -> {OUT}/")
    print(f"Once-bak (atipik): {len(flagged)}  Temiz: {len(clean)}  Okunamayan: {len(broken)}")
    print(f"Rapor: {md}")
    print(f"CSV:   {csv_path}")
    print("\nSonraki adim: contact_XX.jpg sayfalarini gozden gecir. Duzeltilecek kareyi")
    print("ETIKETLE.cmd (labelme) ile ac, duzelt, reviewed yap. Iyi gorunenleri")
    print("onayla.py ile toplu onaylayabilirsin.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
