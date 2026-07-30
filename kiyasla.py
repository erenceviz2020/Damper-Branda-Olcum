"""Iki segmentasyon modelinin ciktilarini yan yana kiyaslar (gorsel + metrik).

Ayni karelerde iki modeli calistirir, maskeleri cizer, yan yana koyar ve
maske IoU (uyum) hesaplar. Amac: yeni egitilen modelin eskisi kadar/daha iyi
algilayip dogru "ortuyor" mu gormek. GPU'yu tek seferde bir model kullanir
(egitimle es zamanli calistirmayin — once egitim bitsin).

Kullanim:
    python kiyasla.py --kaynak veri/images/val
    python kiyasla.py --eski weights/dumper_seg_cam6_v6.pt \\
                      --yeni weights/dumper_seg_cam6_v7.pt

--eski/--yeni yerine eski --v5/--v6 adlari da calisir.
Cikti: <cikti>/<stem>.jpg  (sol=eski, sag=yeni) + _ozet.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

CONF = 0.20
IMGSZ = 960
IOU_FARK = 0.85   # bu IoU'nun altinda v5/v6 belirgin ayrisiyor -> incele


def masks_from(result, np, cv2, h, w):
    """Sonuctan (maske_bool, alan, conf) listesi (buyukten kucuge)."""
    out = []
    if result.masks is None:
        return out
    for m, conf in zip(result.masks.data.cpu().numpy(),
                       result.boxes.conf.cpu().numpy()):
        binary = cv2.resize(m, (w, h)) > 0.5
        area = int(binary.sum())
        if area > 0:
            out.append((binary, area, float(conf)))
    out.sort(key=lambda t: -t[1])
    return out


def draw(image, masks, np, cv2, color):
    vis = image.copy()
    for binary, _, _ in masks:
        overlay = vis.copy()
        overlay[binary] = color
        vis = cv2.addWeighted(overlay, 0.40, vis, 0.60, 0)
        cnts, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, color, 2, cv2.LINE_AA)
    return vis


def label_bar(vis, text, np, cv2):
    bar = np.full((30, vis.shape[1], 3), 24, dtype=np.uint8)
    cv2.putText(bar, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (235, 235, 235), 1, cv2.LINE_AA)
    return np.vstack([vis, bar])


def main() -> int:
    try:
        import cv2
        import numpy as np
        from ultralytics import YOLO
    except ImportError as exc:
        sys.exit(f"HATA: eksik paket ({exc}); .venv-train ile calistir")

    parser = argparse.ArgumentParser()
    parser.add_argument("--eski", "--v5", dest="v5", type=Path,
                        default=Path("weights/dumper_seg_cam6_v6.pt"),
                        help="Referans (eski) model")
    parser.add_argument("--yeni", "--v6", dest="v6", type=Path,
                        default=Path("weights/dumper_seg_cam6_v7.pt"),
                        help="Kiyaslanacak (yeni egitilen) model")
    parser.add_argument("--kaynak", type=Path, default=Path("veri/images/val"))
    parser.add_argument("--cikti", type=Path, default=Path("runs/kiyas"))
    args = parser.parse_args()

    for p in (args.v5, args.v6):
        if not p.is_file():
            sys.exit(f"HATA: model yok: {p}")
    images = sorted(p for p in args.kaynak.glob("*")
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        sys.exit(f"HATA: {args.kaynak} icinde goruntu yok")

    args.cikti.mkdir(parents=True, exist_ok=True)
    print(f"{len(images)} kare | v5 vs v6 | -> {args.cikti}/")

    # GPU'yu tek tek kullan: once v5 tum kareler, sonra v6
    def infer_all(weight):
        model = YOLO(str(weight))
        res = {}
        for img in images:
            r = model.predict(str(img), imgsz=IMGSZ, conf=CONF,
                              retina_masks=True, verbose=False)[0]
            res[img.name] = r
        return res

    print("v5 calisiyor...")
    r5 = infer_all(args.v5)
    print("v6 calisiyor...")
    r6 = infer_all(args.v6)

    rows = []
    for img in images:
        image = cv2.imread(str(img), cv2.IMREAD_COLOR)
        h, w = image.shape[:2]
        m5 = masks_from(r5[img.name], np, cv2, h, w)
        m6 = masks_from(r6[img.name], np, cv2, h, w)

        # ana maske IoU (uyum)
        iou = 1.0
        if m5 and m6:
            a, b = m5[0][0], m6[0][0]
            inter = np.logical_and(a, b).sum()
            union = np.logical_or(a, b).sum()
            iou = float(inter / union) if union else 0.0
        elif m5 or m6:
            iou = 0.0  # biri buldu digeri bulamadi

        c5 = m5[0][2] if m5 else 0.0
        c6 = m6[0][2] if m6 else 0.0
        a5 = (m5[0][1] / (h * w) * 100) if m5 else 0.0
        a6 = (m6[0][1] / (h * w) * 100) if m6 else 0.0

        vis5 = label_bar(draw(image, m5, np, cv2, (0, 90, 255)),
                         f"v5  n={len(m5)} alan={a5:.1f}% conf={c5:.2f}", np, cv2)
        vis6 = label_bar(draw(image, m6, np, cv2, (60, 210, 40)),
                         f"v6  n={len(m6)} alan={a6:.1f}% conf={c6:.2f}", np, cv2)
        gap = np.full((vis5.shape[0], 6, 3), 60, dtype=np.uint8)
        side = np.hstack([vis5, gap, vis6])
        top = np.full((26, side.shape[1], 3), 18, dtype=np.uint8)
        cv2.putText(top, f"{img.stem}  IoU(v5,v6)={iou:.2f}", (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 220, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(args.cikti / f"{img.stem}.jpg"),
                    np.vstack([top, side]), [cv2.IMWRITE_JPEG_QUALITY, 88])

        rows.append((img.stem, len(m5), len(m6), a5, a6, c5, c6, iou))

    # ozet
    farkli = [r for r in rows if r[7] < IOU_FARK]
    sadece5 = [r for r in rows if r[1] > 0 and r[2] == 0]
    sadece6 = [r for r in rows if r[2] > 0 and r[1] == 0]
    rows.sort(key=lambda r: r[7])
    lines = [
        "# v5 vs v6 Kiyas Ozeti", "",
        f"- Kare: **{len(rows)}**",
        f"- Belirgin ayrisan (IoU<{IOU_FARK}): **{len(farkli)}**",
        f"- Sadece v5 buldu (v6 kacirdi): **{len(sadece5)}**",
        f"- Sadece v6 buldu (v5 kacirdi): **{len(sadece6)}**",
        f"- Ortalama IoU: **{sum(r[7] for r in rows)/len(rows):.3f}**",
        "", "| kare | v5_n | v6_n | v5_alan% | v6_alan% | v5_conf | v6_conf | IoU |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:.1f} | {r[4]:.1f} "
                     f"| {r[5]:.2f} | {r[6]:.2f} | {r[7]:.2f} |")
    (args.cikti / "_ozet.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Bitti. Ayrisan: {len(farkli)}  sadece-v5: {len(sadece5)}  "
          f"sadece-v6: {len(sadece6)}")
    print(f"Ozet: {args.cikti / '_ozet.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
