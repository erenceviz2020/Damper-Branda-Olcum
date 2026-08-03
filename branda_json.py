"""Sanal brandanin cizildigi koordinatlari sade bir JSON olarak disa aktarir.

Kullanim:
    python branda_json.py ornek_girdiler
    python branda_json.py tek_gorsel.jpg --cikti branda.json

Goruntuleri isler ve her kare icin brandanin oturdugu **dortgenin dort
kosesini** yazar. Amac: brandayi kendi tarafinizda (baska bir uygulamada,
baska bir dilde) siz cizebilesiniz -- bu paketin urettigi PNG'ye bagimli
kalmadan.

reports/ altindaki tam rapor kare basina ~25 KB'lik teshis verisi icerir;
bu script ondan yalnizca entegrasyon icin gereken alanlari suzer.

Cikti semasi (surum 2):

    {
      "surum": 2,
      "koordinat_sistemi": "piksel, sol-ust (0,0), x saga, y asagi",
      "nokta_sirasi": "sol-ust, sag-ust, sag-alt, sol-alt (saat yonu)",
      "kareler": [
        {
          "image": "cam6_...jpg",
          "status": "accepted",          // accepted | rejected | error
          "reason": null,                // ret sebebi (accepted ise null)
          "image_size": {"width": 1920, "height": 1080},
          "confidence": 0.9294,
          "tarp_polygon": [[x,y], [x,y], [x,y], [x,y]],
          "area_px": 472841.25,
          "area_m2": null,               // config'te pixels_per_meter dolduysa
          "mask_coverage_ratio": 0.9977,
          "strategy": "wall_fit_quadrilateral",
          "olcu": {                      // yaklasik en/boy (bkz. README bolum 9)
            "hesaplandi": true,
            "dorse_uzunluk_cm": 760,
            "dorse_genislik_cm": 250,
            "branda_uzunluk_cm": 745,
            "branda_genislik_cm": 234,
            "guven": "yuksek",           // yuksek | orta | dusuk
            "kalibrasyon": "bed_width",
            "olculen": {"uzunluk": true, "genislik": false},
            "sebep": null                // hesaplanamadiysa sebebi
          }
        }
      ]
    }

Reddedilen karelerde `tarp_polygon` null'dur -- sistem fail-closed calisir,
emin olmadigi kareye branda cizmez (bkz. README bolum 4).  Ayni sekilde
olcu uretilemeyen karede `olcu.hesaplandi` false olur ve sayilar null gelir;
`olcu.sebep` neden uretilemedigini soyler.

`olcu.olculen`, hangi degerin gercekten olculdugunu soyler: varsayilan
kalibrasyonda dorse genisligi referans alinir (config'ten), uzunluk olculur.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from src.config import load_config
from src.pipeline import TarpPipeline

SEMA_SURUMU = 2


def _olcu_ozeti(measurement: dict[str, Any], status: Any) -> dict[str, Any]:
    """Olcum raporunu entegrasyon icin sade Turkce alanlara indirger."""
    dimensions = measurement.get("dimensions") or {}
    bed = dimensions.get("bed") or {}
    tarp = dimensions.get("tarp") or {}
    hesaplandi = dimensions.get("available") is True
    # Reddedilen karede rapora hic olcum blogu yazilmaz; sebep alanini bos
    # birakmak yerine kare durumunu soyleyelim.
    sebep = dimensions.get("reason")
    if not hesaplandi and sebep is None:
        sebep = "kare_kabul_edilmedi" if status != "accepted" else "olcum_yok"
    return {
        "hesaplandi": hesaplandi,
        "dorse_uzunluk_cm": bed.get("length_cm") if hesaplandi else None,
        "dorse_genislik_cm": bed.get("width_cm") if hesaplandi else None,
        # Derinlik olculmez, tahmin edilir -- kaynak alani bunu soyler.
        "dorse_derinlik_cm": bed.get("depth_cm") if hesaplandi else None,
        "derinlik_kaynagi": bed.get("depth_source") if hesaplandi else None,
        "branda_uzunluk_cm": tarp.get("length_cm") if hesaplandi else None,
        "branda_genislik_cm": tarp.get("width_cm") if hesaplandi else None,
        "guven": (
            {"high": "yuksek", "medium": "orta", "low": "dusuk"}.get(
                str(dimensions.get("confidence"))
            )
            if hesaplandi
            else None
        ),
        "kalibrasyon": dimensions.get("calibration") if hesaplandi else None,
        "olculen": (
            {
                "uzunluk": tarp.get("length_source") == "measured",
                "genislik": tarp.get("width_source") == "measured",
            }
            if hesaplandi
            else None
        ),
        "sebep": sebep,
    }


def _kare_ozeti(report: dict[str, Any], source: Path) -> dict[str, Any]:
    """Tam rapordan entegrasyon icin gereken alanlari suzer."""
    segmentation = report.get("segmentation") or {}
    render = report.get("render") or {}
    measurement = report.get("measurement") or {}
    diagnostics = render.get("tarp_diagnostics") or {}

    # image_shape (height, width) sirasinda gelir.
    shape = segmentation.get("image_shape")
    boyut = None
    if isinstance(shape, (list, tuple)) and len(shape) >= 2:
        boyut = {"width": int(shape[1]), "height": int(shape[0])}

    polygon = render.get("tarp_polygon")
    if isinstance(polygon, (list, tuple)):
        polygon = [[float(x), float(y)] for x, y in polygon]
    else:
        polygon = None

    return {
        "image": source.name,
        "status": report.get("status"),
        "reason": report.get("reason"),
        "image_size": boyut,
        "confidence": report.get("confidence"),
        "tarp_polygon": polygon,
        "area_px": measurement.get("area_px"),
        "area_m2": measurement.get("area_m2"),
        "mask_coverage_ratio": render.get("mask_coverage_ratio"),
        "strategy": diagnostics.get("strategy"),
        "olcu": _olcu_ozeti(measurement, report.get("status")),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sanal brandanin dortgen kose koordinatlarini JSON olarak yazar."
    )
    parser.add_argument("input", type=Path,
                        help="Tek gorsel veya islenecek klasor.")
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().with_name("config.yaml"),
                        help="YAML config (varsayilan: proje config.yaml).")
    parser.add_argument("--cikti", type=Path, default=Path("branda.json"),
                        help="Yazilacak JSON (varsayilan: branda.json).")
    parser.add_argument("--yalniz-kabul", action="store_true",
                        help="Yalnizca kabul edilen kareleri yaz.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    project_root = Path(config["project_root"])
    pipeline = TarpPipeline(config, project_root=project_root)
    results = pipeline.run(args.input)

    kareler: list[dict[str, Any]] = []
    for item in results:
        if args.yalniz_kabul and item.status != "accepted":
            continue
        try:
            report = json.loads(item.report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Rapor okunamadi ({item.report_path.name}): {exc}", file=sys.stderr)
            continue
        kareler.append(_kare_ozeti(report, item.source))

    belge = {
        "surum": SEMA_SURUMU,
        "koordinat_sistemi": "piksel, sol-ust (0,0), x saga, y asagi",
        "nokta_sirasi": "sol-ust, sag-ust, sag-alt, sol-alt (saat yonu)",
        "aciklama": (
            "tarp_polygon, sanal brandanin oturdugu dortgenin dort kosesidir. "
            "Reddedilen karelerde null'dur."
        ),
        "olcu_aciklamasi": (
            "olcu bloklari YAKLASIK degerlerdir; tek kameradan birebir dogru "
            "sonuc alinamaz. Varsayilan kalibrasyonda dorse genisligi referans "
            "alinir, uzunluk olculur (bkz. README bolum 9)."
        ),
        "kareler": kareler,
    }

    args.cikti.parent.mkdir(parents=True, exist_ok=True)
    args.cikti.write_text(
        json.dumps(belge, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    kabul = sum(k["status"] == "accepted" for k in kareler)
    print(f"Yazildi: {args.cikti}")
    print(f"  {len(kareler)} kare ({kabul} kabul, {len(kareler) - kabul} ret/hata)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
