"""Yaklasik en/boy olcumu: branda dortgeninden santimetre degerleri.

Kamera kantara tepeden bakar ama tam dik degildir ve genis acili bir
objektif kullanir; bu yuzden brandanin dortgeni yamuktur -- karsilikli iki
kenar birbirine esit degildir.  Her boyut, karsilikli kenarlarin **harmonik**
ortalamasi olarak alinir.  Bunun aritmetik ortalamaya tercih edilme sebebi
geometrik: karsilikli iki kenar z1 ve z2 derinliklerinde ise izdusum
uzunluklari w1 = fW/z1 ve w2 = fW/z2 olur; bu ikisinin harmonik ortalamasi
tam olarak 2fW/(z1+z2) = fW/z_ort, yani **ortalama derinlikteki** izdusum
uzunlugudur.  Uzun kenarlar da z1'den z2'ye uzandigi icin ortalama derinlikte
olculur, dolayisiyla en ve boy ayni derinlikte kiyaslanmis olur.  Ornek
karelerde iki yontem arasindaki fark medyan %3.3, en fazla %4.9'dur.

Karsilikli kenarlar arasindaki bagil sapma ``spread_ratio`` olarak
raporlanir ve guven gostergesidir.  Esikler bu kameranin 15 kabul edilmis
karesinde olculdu: boy sapmasi medyan 0.089 / en fazla 0.134, en sapmasi
medyan 0.363 / en fazla 0.433.  En sapmasinin buyuk olmasi kusur degil,
bu kameranin geometrisinin dogal sonucudur -- bu yuzden iki eksenin esigi
ayridir ve varsayilanlar olculen dagilimin uzerine pay birakacak sekilde
secildi.  Esigi asan kare, bu kamera icin *alisilmadik* duruyor demektir
(kadraj kenarina cok kaymis arac, yarim kalmis maske).

Piksel -> santimetre cevrimi iki sekilde kalibre edilebilir.

``bed_width`` (varsayilan)
    Kasa agzinin genisligi cetvel kabul edilir.  Damperli dorse genisligi
    mevzuatla sinirli (<= 255 cm) ve sahada pratikte tek tip oldugu icin bu,
    saha olcumu gerektirmeyen ve kameranin uzakligindan / kasanin yerden
    yuksekliginden etkilenmeyen en dayanikli yontemdir.  Genislik referans
    alinir, boy olculur.

``pixels_per_meter``
    Kadrajda gercek uzunlugu bilinen bir referanstan (kantar platformu gibi)
    bir kez kalibre edilir; boy ve en'in ikisi de olculur.  Dikkat: kasa
    agzi yerden ~2-3 m yukarida oldugu icin kameraya yerdeki referanstan
    daha yakindir ve buyuk gorunur.  Yer duzleminden alinan ham olcek
    kasayi oldugundan buyuk olcer; dogru sonuc icin olcegin kasa agzi
    yuksekliginde kalibre edilmesi gerekir.

Dorse dis olcusu, olculen kasa agzina her kenardan ``wall_thickness_cm``
eklenerek bulunur (model kasa agzini gorur, sasi/camurluk hattini gormez).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from .geometry import order_quadrilateral


class MeasurementError(ValueError):
    """Raised when the dimension-measurement configuration is malformed."""


CALIBRATION_MODES = ("bed_width", "pixels_per_meter")

DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "calibration": "bed_width",
    # Havuz tipi damperli dorsede kasa agzi ic genisligi. Dis genislik
    # bunun uzerine iki duvar kalinligi eklenerek bulunur (234 + 2*8 = 250).
    "reference_bed_width_cm": 234.0,
    "wall_thickness_cm": 8.0,
    # Brandanin baglama/kenar payi. 0 = raporlanan olcu tam kasa agzi olcusu.
    "tarp_allowance_cm": 0.0,
    # Musteriye gosterilen degerin yuvarlandigi adim. 0 = yuvarlama yok.
    "round_to_cm": 5.0,
    # Karsilikli kenar sapmasi esikleri; bu kamerada 15 karede olculdu.
    "max_length_spread_high": 0.20,
    "max_length_spread_medium": 0.30,
    "max_width_spread_high": 0.55,
    "max_width_spread_medium": 0.70,
    # Bu araligin disina dusen dorse boyu makul degil sayilir (maske hatasi).
    "min_plausible_bed_length_cm": 300.0,
    "max_plausible_bed_length_cm": 1600.0,
}

# Kasa derinligi TAHMINI icin varsayilan tablo. Derinlik goruntuden
# olculemez (kasa dibi tepeden bakan tek kamerada guvenilir gorunmuyor);
# arac sinifi ile birlikte degistigi icin olculen boy kaba bir gostergedir.
DEPTH_DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "default_cm": 140.0,
    "by_length_cm": [
        {"max_length_cm": 450.0, "depth_cm": 90.0},
        {"max_length_cm": 600.0, "depth_cm": 120.0},
        {"max_length_cm": 750.0, "depth_cm": 140.0},
        {"max_length_cm": 1600.0, "depth_cm": 155.0},
    ],
}


def _mapping(config: Mapping[str, Any] | None, key: str) -> Mapping[str, Any]:
    value = (config or {}).get(key)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise MeasurementError(f"measurement bolumu '{key}' bir sozluk olmali")
    return value


def _number(
    section: Mapping[str, Any],
    key: str,
    *,
    minimum: float | None = None,
) -> float:
    value = section.get(key, DEFAULTS[key])
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MeasurementError(f"measurement.dimensions.{key} sayisal olmali")
    numeric = float(value)
    if not np.isfinite(numeric):
        raise MeasurementError(f"measurement.dimensions.{key} sonlu bir sayi olmali")
    if minimum is not None and numeric < minimum:
        raise MeasurementError(f"measurement.dimensions.{key} >= {minimum} olmali")
    return numeric


def _rounded(value: float, step: float) -> float:
    """Musteriye gosterilecek degeri ``step`` adimina yuvarla."""

    if step <= 0:
        return round(float(value), 1)
    return float(round(float(value) / step) * step)


def _depth_estimate(
    bed_length_cm: float, section: Mapping[str, Any]
) -> tuple[float | None, str]:
    """Olculen boya gore kasa derinligini TAHMIN et.

    Bu deger olculmez, siniflandirilir: boy hangi araliga dusuyorsa o
    araligin tipik derinligi verilir.  Hata payi buyuktur (+-20-25 cm), bu
    yuzden kaynak alani her zaman ``estimated_from_length`` olarak
    isaretlenir ve arayuz bunu "tahmin" rozetiyle gosterir; kullanici
    duzeltince kaynak ``user`` olur.
    """

    table = section.get("depth_estimate")
    if table is None:
        table = DEPTH_DEFAULTS
    if not isinstance(table, Mapping):
        raise MeasurementError("measurement.dimensions.depth_estimate sozluk olmali")

    enabled = table.get("enabled", DEPTH_DEFAULTS["enabled"])
    if not isinstance(enabled, bool):
        raise MeasurementError(
            "measurement.dimensions.depth_estimate.enabled mantiksal olmali"
        )
    if not enabled:
        return None, "disabled"

    default_cm = table.get("default_cm", DEPTH_DEFAULTS["default_cm"])
    if isinstance(default_cm, bool) or not isinstance(default_cm, (int, float)):
        raise MeasurementError(
            "measurement.dimensions.depth_estimate.default_cm sayisal olmali"
        )

    rows = table.get("by_length_cm", DEPTH_DEFAULTS["by_length_cm"])
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        raise MeasurementError(
            "measurement.dimensions.depth_estimate.by_length_cm liste olmali"
        )

    # Kucukten buyuge sirala ki config'teki satir sirasi sonucu degistirmesin.
    parsed: list[tuple[float, float]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise MeasurementError("depth_estimate.by_length_cm satirlari sozluk olmali")
        limit = row.get("max_length_cm")
        depth = row.get("depth_cm")
        for value, label in ((limit, "max_length_cm"), (depth, "depth_cm")):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise MeasurementError(f"depth_estimate.by_length_cm.{label} sayisal olmali")
        parsed.append((float(limit), float(depth)))
    parsed.sort(key=lambda item: item[0])

    for limit, depth in parsed:
        if bed_length_cm <= limit:
            return round(depth, 1), "estimated_from_length"
    return round(float(default_cm), 1), "estimated_default"


def _edge_pair(length_a: float, length_b: float) -> tuple[float, float]:
    """Karsilikli iki kenardan ortalama derinlikteki olcuyu ve sapmayi dondur.

    Harmonik ortalama kullanilir: perspektifte karsilikli kenarlarin harmonik
    ortalamasi tam olarak dortgenin orta derinligindeki izdusum uzunlugudur
    (modul aciklamasindaki turetme).  Sapma, aritmetik ortalamaya
    normalize edilir; boylece 0 = kenarlar esit, 1 = bir kenar digerinin
    ucte biri kadar.
    """

    total = length_a + length_b
    if total <= 0.0 or length_a <= 0.0 or length_b <= 0.0:
        return 0.0, 0.0
    harmonic = 2.0 * length_a * length_b / total
    return harmonic, abs(length_a - length_b) / (total / 2.0)


def quad_axes(
    polygon: np.ndarray | Sequence[Sequence[float]],
) -> dict[str, Any]:
    """Dortgenin uzun/kisa eksenlerini ve piksel olculerini cikar.

    Donen ``length_axis`` / ``width_axis``, olcunun alindigi orta cizgilerdir:
    karsilikli kenarlarin orta noktalarini birlestirirler.  Gorsele cizilen
    olcu cizgileri de bunlardir, boylece cizgi ile sayi ayrisamaz.
    """

    ordered = np.asarray(order_quadrilateral(polygon), dtype=np.float64)
    top_left, top_right, bottom_right, bottom_left = ordered

    top = float(np.linalg.norm(top_right - top_left))
    bottom = float(np.linalg.norm(bottom_right - bottom_left))
    right = float(np.linalg.norm(bottom_right - top_right))
    left = float(np.linalg.norm(top_left - bottom_left))

    horizontal, horizontal_spread = _edge_pair(top, bottom)
    vertical, vertical_spread = _edge_pair(right, left)

    # Yatay ciftin orta cizgisi kisa kenarlarin orta noktalarini birlestirir.
    horizontal_axis = (
        (top_left + bottom_left) / 2.0,
        (top_right + bottom_right) / 2.0,
    )
    vertical_axis = (
        (top_left + top_right) / 2.0,
        (bottom_left + bottom_right) / 2.0,
    )

    if horizontal >= vertical:
        length_px, length_spread, length_axis = horizontal, horizontal_spread, horizontal_axis
        width_px, width_spread, width_axis = vertical, vertical_spread, vertical_axis
        length_edges, width_edges = (top, bottom), (right, left)
    else:
        length_px, length_spread, length_axis = vertical, vertical_spread, vertical_axis
        width_px, width_spread, width_axis = horizontal, horizontal_spread, horizontal_axis
        length_edges, width_edges = (right, left), (top, bottom)

    return {
        "quad": ordered,
        "length_px": length_px,
        "width_px": width_px,
        "length_edges_px": [round(value, 2) for value in length_edges],
        "width_edges_px": [round(value, 2) for value in width_edges],
        "length_spread_ratio": length_spread,
        "width_spread_ratio": width_spread,
        "length_axis": length_axis,
        "width_axis": width_axis,
    }


def _disabled(reason: str, *, enabled: bool = False) -> dict[str, Any]:
    return {
        "enabled": enabled,
        "available": False,
        "reason": reason,
        "calibration": None,
        "cm_per_px": None,
        "bed": None,
        "tarp": None,
        "pixels": None,
        "confidence": None,
        "warnings": [],
    }


def measure_dimensions(
    polygon: np.ndarray | Sequence[Sequence[float]] | None,
    measurement_config: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Branda dortgeninden dorse ve branda en/boy degerlerini hesapla.

    Emin olunamayan durumda sayi uretilmez: dortgen yoksa, olcek gecersizse
    ya da olculen boy makul araligin disindaysa rapor ``available: False``
    doner ve arayuz "olculemedi" gosterir.  Boru hattinin geri kalani gibi
    bu adim da fail-closed calisir.
    """

    section = _mapping(measurement_config, "dimensions")
    enabled = section.get("enabled", DEFAULTS["enabled"])
    if not isinstance(enabled, bool):
        raise MeasurementError("measurement.dimensions.enabled mantiksal olmali")
    if not enabled:
        return _disabled("disabled")
    if polygon is None:
        return _disabled("no_polygon", enabled=True)

    calibration = section.get("calibration", DEFAULTS["calibration"])
    if calibration not in CALIBRATION_MODES:
        raise MeasurementError(
            "measurement.dimensions.calibration "
            f"{' veya '.join(CALIBRATION_MODES)} olmali"
        )

    reference_width = _number(section, "reference_bed_width_cm", minimum=1.0)
    wall_thickness = _number(section, "wall_thickness_cm", minimum=0.0)
    allowance = _number(section, "tarp_allowance_cm", minimum=0.0)
    round_step = _number(section, "round_to_cm", minimum=0.0)
    length_high = _number(section, "max_length_spread_high", minimum=0.0)
    length_medium = _number(section, "max_length_spread_medium", minimum=0.0)
    width_high = _number(section, "max_width_spread_high", minimum=0.0)
    width_medium = _number(section, "max_width_spread_medium", minimum=0.0)
    min_length = _number(section, "min_plausible_bed_length_cm", minimum=0.0)
    max_length = _number(section, "max_plausible_bed_length_cm", minimum=0.0)

    try:
        axes = quad_axes(polygon)
    except ValueError:
        return _disabled("invalid_polygon", enabled=True)

    length_px = float(axes["length_px"])
    width_px = float(axes["width_px"])
    if length_px <= 0.0 or width_px <= 0.0:
        return _disabled("degenerate_polygon", enabled=True)

    warnings: list[str] = []
    if calibration == "bed_width":
        cm_per_px = reference_width / width_px
        width_source = "reference"
        length_source = "measured"
    else:
        scale = (measurement_config or {}).get("pixels_per_meter")
        if isinstance(scale, bool) or not isinstance(scale, (int, float)):
            return _disabled("pixels_per_meter_missing", enabled=True)
        scale = float(scale)
        if not np.isfinite(scale) or scale <= 0.0:
            return _disabled("pixels_per_meter_invalid", enabled=True)
        cm_per_px = 100.0 / scale
        width_source = "measured"
        length_source = "measured"

    tarp_length = length_px * cm_per_px + 2.0 * allowance
    tarp_width = width_px * cm_per_px + 2.0 * allowance
    bed_length = length_px * cm_per_px + 2.0 * wall_thickness
    bed_width = width_px * cm_per_px + 2.0 * wall_thickness

    if not (min_length <= bed_length <= max_length):
        report = _disabled("implausible_length", enabled=True)
        report["pixels"] = _pixel_report(axes)
        report["measured_bed_length_cm"] = round(bed_length, 1)
        return report

    # Iki eksenin sapmasi ayri esiklerle degerlendirilir: bu kamerada uzun
    # kenarlar birbirine yakin (medyan 0.089), kisa kenarlar dogal olarak
    # cok daha ayrik (medyan 0.363).  Kotu olan eksen sonucu belirler.
    confidence = "high"
    if (
        axes["length_spread_ratio"] > length_medium
        or axes["width_spread_ratio"] > width_medium
    ):
        confidence = "low"
    elif (
        axes["length_spread_ratio"] > length_high
        or axes["width_spread_ratio"] > width_high
    ):
        confidence = "medium"
    if confidence != "high":
        warnings.append("perspective_spread_high")

    return {
        "enabled": True,
        "available": True,
        "reason": None,
        "calibration": calibration,
        "cm_per_px": round(cm_per_px, 5),
        "reference": {
            "bed_width_cm": reference_width if calibration == "bed_width" else None,
            "wall_thickness_cm": wall_thickness,
            "tarp_allowance_cm": allowance,
            "round_to_cm": round_step,
        },
        "pixels": _pixel_report(axes),
        "bed": _dimension_entry(
            bed_length,
            bed_width,
            round_step,
            length_source,
            width_source,
            depth=_depth_estimate(bed_length, section),
        ),
        "tarp": _dimension_entry(
            tarp_length, tarp_width, round_step, length_source, width_source
        ),
        "confidence": confidence,
        "warnings": warnings,
    }


def _pixel_report(axes: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "length_px": round(float(axes["length_px"]), 2),
        "width_px": round(float(axes["width_px"]), 2),
        "length_edges_px": list(axes["length_edges_px"]),
        "width_edges_px": list(axes["width_edges_px"]),
        "length_spread_ratio": round(float(axes["length_spread_ratio"]), 4),
        "width_spread_ratio": round(float(axes["width_spread_ratio"]), 4),
    }


def _dimension_entry(
    length_cm: float,
    width_cm: float,
    round_step: float,
    length_source: str,
    width_source: str,
    depth: tuple[float | None, str] | None = None,
) -> dict[str, Any]:
    # Yalnizca olculen deger yuvarlanir. Referanstan gelen deger tanimi
    # geregi kesindir; onu 5'e yuvarlamak 234 cm'i 235 cm gibi gosterip
    # olculmus bir sayi izlenimi verir.
    rounded_length = (
        _rounded(length_cm, round_step)
        if length_source == "measured"
        else round(float(length_cm), 1)
    )
    rounded_width = (
        _rounded(width_cm, round_step)
        if width_source == "measured"
        else round(float(width_cm), 1)
    )
    entry = {
        "length_cm": rounded_length,
        "width_cm": rounded_width,
        "length_cm_raw": round(float(length_cm), 1),
        "width_cm_raw": round(float(width_cm), 1),
        "length_source": length_source,
        "width_source": width_source,
        # Dortgen olarak alan; olculen en/boy ile birebir tutarli olmasi icin
        # piksel alanindan degil bu iki degerden hesaplanir.
        "area_m2": round(rounded_length * rounded_width / 10_000.0, 2),
    }
    if depth is not None:
        depth_cm, depth_source = depth
        entry["depth_cm"] = depth_cm
        # Kaynak hicbir zaman "measured" olmaz: derinlik olculmuyor, tahmin
        # ediliyor. Arayuz bu alana bakip "tahmin" rozetini gosterir.
        entry["depth_source"] = depth_source
    return entry
