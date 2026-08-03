"""Kasaya yuk yerlestirme hesabi -- izgara istifleme.

Branda kasa duvarinin ustune oturur, yani **branda hizasi = kasa agzi
duzlemi**.  Bu modulun butun hesabi tek bir kisita dayanir:

    istif yuksekligi <= kasa derinligi

Yerlestirme modeli izgara istiflemedir: bir katmanda yukler tek yonelimde,
satir/sutun duzeninde dizilir; iki yonelim (duz ve 90 derece cevrilmis)
denenir ve cok alan secilir.  Katmanlar ust uste yiginir.

*Bilincli sinir:* bir katmanda karisik yonelim (bir kismi duz, kalan seride
cevrilmis) hesaba katilmaz.  Gercek kapasite bazen birkac adet daha fazla
olabilir.  Buradaki tercih, sonucun kullaniciya aciklanabilir ve
cizilebilir olmasi; "3 sira x 2 sutun x 4 kat" denetlenebilir bir cevaptir,
bin-packing cozucusunun ciktisi degildir.

Modul saf matematiktir: web, dosya sistemi ya da model bagimliligi yoktur.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from math import ceil, floor
from typing import Any

# Bolme kalanindaki kayan nokta gurultusu yuzunden tam sigan yukun
# sigmiyor gorunmesini engeller: 700 / 100 = 6.999... -> 7.
_EPSILON = 1e-9

# durum degerleri
UYGUN = "uygun"
# Istenen adet sigmiyor ve kisit YUKSEKLIK: istiflemeye devam etmek branda
# hizasini asardi. Yalnizca bu durumda asim_cm anlamlidir.
ASILDI = "asildi"
# Istenen adet sigmiyor ama kisit yukseklik degil: yuk istiflenemiyor ya da
# derinlik bilinmiyor. Branda hizasi asilmis sayilmaz, sadece yer yok.
KAPASITE_YETERSIZ = "kapasite_yetersiz"
SIGMIYOR_TABAN = "sigmiyor_taban"
SIGMIYOR_YUKSEKLIK = "sigmiyor_yukseklik"


class PlannerError(ValueError):
    """Gecersiz kasa/yuk olcusu."""


@dataclass(frozen=True)
class Bed:
    """Kasanin ic olculeri (cm).  ``depth_cm`` bilinmiyorsa None."""

    length_cm: float
    width_cm: float
    depth_cm: float | None = None


@dataclass(frozen=True)
class Load:
    """Tek bir yuk biriminin olculeri (cm) ve istenen adet.

    ``unit_weight_kg`` verilir ve ``plan_load``a bir tasima limiti gecilirse
    kapasite ayrica agirlikla sinirlanir.  Insaat malzemesinde baglayici kisit
    genelde hacim degil agirliktir: 760 torba cimento kasaya sigar ama 38 ton
    eder, hicbir dorse tasiyamaz.
    """

    length_cm: float
    width_cm: float
    height_cm: float
    quantity: int
    stackable: bool = True
    name: str | None = None
    unit_weight_kg: float | None = None


# --------------------------------------------------------------- dokme yuk
# Insaat malzemesi cogu zaman ayrik birim degildir: kum, cakil, micir, dokme
# cimento kasaya dokulur.  O durumda "adet" diye bir sey yoktur; kisit hacim,
# tonaj ve malzemenin dogal sev acisidir.  Asagidaki tablo gevsek (yiginda)
# degerlerdir; saha degerleri farkli olabilir, cagirirken gecilebilir.
MALZEMELER: dict[str, dict[str, float]] = {
    "kum": {"yogunluk_t_m3": 1.55, "sev_acisi_derece": 34.0},
    "cakil": {"yogunluk_t_m3": 1.60, "sev_acisi_derece": 37.0},
    "micir": {"yogunluk_t_m3": 1.50, "sev_acisi_derece": 38.0},
    "cimento_dokme": {"yogunluk_t_m3": 1.45, "sev_acisi_derece": 30.0},
    "toprak": {"yogunluk_t_m3": 1.45, "sev_acisi_derece": 35.0},
}

# Istenen tonaj kasaya sigiyor ama yasal tasima limitini asiyor.
TONAJ_ASIMI = "tonaj_limiti_asildi"


@dataclass(frozen=True)
class BulkLoad:
    """Dokme yuk: adet degil, hacim/tonaj ve dogal sev acisi ile tanimlanir."""

    name: str | None = None
    density_t_m3: float = 1.55
    repose_angle_deg: float = 34.0
    requested_tonnage_t: float | None = None
    requested_volume_m3: float | None = None
    # Tepeleme yukleme: malzeme kasa agzinin uzerinde dogal sev acisiyla
    # bir sirt olusturur. Brandayi asan asil sebep genelde budur.
    heaped: bool = False

    @classmethod
    def from_material(cls, ad: str, **kwargs: Any) -> "BulkLoad":
        if ad not in MALZEMELER:
            raise PlannerError(f"tanimsiz malzeme: {ad}")
        veri = MALZEMELER[ad]
        return cls(
            name=ad,
            density_t_m3=veri["yogunluk_t_m3"],
            repose_angle_deg=veri["sev_acisi_derece"],
            **kwargs,
        )


def plan_bulk_load(
    bed: Bed,
    load: BulkLoad,
    *,
    payload_limit_t: float | None = None,
) -> dict[str, Any]:
    """Dokme yukte dolum yuksekligi, branda hizasi asimi ve tonaj kisiti.

    Ayrik yuktekinden farkli olarak burada iki ayri kisit vardir ve pratikte
    genelde **tonaj** baglayicidir: 7.6 x 2.5 x 1.55 m'lik bir kasa 29 m3
    alir, kum dolarsa 45 tonu gecer -- yasal tasima limitinin cok ustu.  Bu
    yuzden ``payload_limit_t`` verildiginde ayrica kontrol edilir.

    ``heaped=True`` ise malzemenin kasa agzi uzerinde dogal sev acisiyla
    olusturdugu sirt da hesaba katilir.  Sirt hacmi ucu kapali bir prizma
    yerine duz prizma olarak alinir; bu, gercek hacmi biraz FAZLA gosterir --
    branda planlamasinda guvenli yon budur.
    """

    _positive(bed.length_cm, "kasa uzunlugu")
    _positive(bed.width_cm, "kasa genisligi")
    if bed.depth_cm is None:
        raise PlannerError("dokme yuk hesabi icin kasa derinligi gerekli")
    depth = _positive(bed.depth_cm, "kasa derinligi")
    density = _positive(load.density_t_m3, "yogunluk")
    angle = float(load.repose_angle_deg)
    if not 0.0 <= angle < 90.0:
        raise PlannerError("dogal sev acisi 0-90 derece arasinda olmali")

    if load.requested_volume_m3 is not None:
        requested_volume = _positive(load.requested_volume_m3, "istenen hacim")
    elif load.requested_tonnage_t is not None:
        requested_volume = _positive(load.requested_tonnage_t, "istenen tonaj") / density
    else:
        raise PlannerError("istenen tonaj ya da hacim verilmeli")

    floor_area_m2 = bed.length_cm * bed.width_cm / 10_000.0
    level_volume_m3 = floor_area_m2 * depth / 100.0
    level_tonnage_t = level_volume_m3 * density
    fill_height_cm = requested_volume / floor_area_m2 * 100.0
    requested_tonnage_t = requested_volume * density

    warnings: list[str] = []
    overflow_cm = max(0.0, fill_height_cm - depth)

    peak_height_cm = 0.0
    heap_volume_m3 = 0.0
    if load.heaped:
        # Sirtin tepe yuksekligi: yarim genislik x tan(sev acisi).
        peak_height_cm = (bed.width_cm / 2.0) * math.tan(math.radians(angle))
        heap_volume_m3 = (
            0.5 * bed.width_cm * peak_height_cm * bed.length_cm / 1_000_000.0
        )
    total_height_cm = min(fill_height_cm, depth) + peak_height_cm
    if load.heaped:
        overflow_cm = max(overflow_cm, total_height_cm - depth)

    durum = UYGUN
    if overflow_cm > _EPSILON:
        durum = ASILDI
        warnings.append("branda_hizasi_asiliyor")
        if load.heaped and fill_height_cm <= depth:
            warnings.append("asim_tepeleme_yuklemeden")

    limit_asildi = False
    # Kasaya hacim olarak sigan tonaj ile tasima limitinin kucugu, pratikte
    # yuklenebilecek tonajdir. Insaat malzemesinde bunlardan genelde ikincisi
    # baglar: 29 m3'luk kasa 45 ton kum alir, hicbir dorse tasiyamaz.
    yuklenebilir_t = level_tonnage_t
    kisit = "hacim"
    if payload_limit_t is not None:
        limit = _positive(payload_limit_t, "tasima limiti")
        if limit < level_tonnage_t:
            yuklenebilir_t = limit
            kisit = "tonaj"
        limit_asildi = requested_tonnage_t > limit + _EPSILON
        if limit_asildi:
            warnings.append(TONAJ_ASIMI)
            if durum == UYGUN:
                durum = TONAJ_ASIMI

    return {
        "durum": durum,
        "kasa": {
            "uzunluk_cm": bed.length_cm,
            "genislik_cm": bed.width_cm,
            "derinlik_cm": depth,
            "taban_alani_m2": round(floor_area_m2, 2),
        },
        "malzeme": {
            "ad": load.name,
            "yogunluk_t_m3": density,
            "sev_acisi_derece": angle,
            "tepeleme": load.heaped,
        },
        # Branda hizasina kadar duz doldurulursa
        "hizaya_kadar_hacim_m3": round(level_volume_m3, 2),
        "hizaya_kadar_tonaj_t": round(level_tonnage_t, 2),
        # Istenen yuk
        "istenen_hacim_m3": round(requested_volume, 2),
        "istenen_tonaj_t": round(requested_tonnage_t, 2),
        "dolum_yuksekligi_cm": round(fill_height_cm, 1),
        "kalan_yukseklik_cm": round(max(0.0, depth - fill_height_cm), 1),
        "doluluk_orani": round(min(1.0, requested_volume / level_volume_m3), 4),
        # Tepeleme
        "tepe_yuksekligi_cm": round(peak_height_cm, 1),
        "tepe_hacmi_m3": round(heap_volume_m3, 2),
        "toplam_yukseklik_cm": round(total_height_cm, 1),
        "asildi": overflow_cm > _EPSILON,
        "asim_cm": round(overflow_cm, 1),
        "tasima_limiti_t": payload_limit_t,
        "tonaj_limiti_asildi": limit_asildi,
        "yuklenebilir_tonaj_t": round(yuklenebilir_t, 2),
        "kisit": kisit,
        "uyarilar": warnings,
    }


def _positive(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PlannerError(f"{label} sayisal olmali")
    numeric = float(value)
    if not numeric > 0.0 or numeric != numeric or numeric == float("inf"):
        raise PlannerError(f"{label} sifirdan buyuk ve sonlu olmali")
    return numeric


def _fit_count(span_cm: float, item_cm: float) -> int:
    return int(floor(span_cm / item_cm + _EPSILON))


def _layer_layout(bed: Bed, load: Load) -> dict[str, Any]:
    """Bir katmana kac adet sigdigini iki yonelimi deneyerek bulur."""

    straight_cols = _fit_count(bed.length_cm, load.length_cm)
    straight_rows = _fit_count(bed.width_cm, load.width_cm)
    turned_cols = _fit_count(bed.length_cm, load.width_cm)
    turned_rows = _fit_count(bed.width_cm, load.length_cm)

    straight = straight_cols * straight_rows
    turned = turned_cols * turned_rows
    if turned > straight:
        return {
            "yonelim": "cevrilmis",
            "adet": turned,
            "sutun": turned_cols,
            "satir": turned_rows,
            # Cizim ve kontrol icin: bu yonelimde bir birimin taban olculeri.
            "birim_boy_cm": load.width_cm,
            "birim_en_cm": load.length_cm,
        }
    return {
        "yonelim": "duz",
        "adet": straight,
        "sutun": straight_cols,
        "satir": straight_rows,
        "birim_boy_cm": load.length_cm,
        "birim_en_cm": load.width_cm,
    }


def _sonuc_iskeleti(bed: Bed, load: Load, layer: dict[str, Any]) -> dict[str, Any]:
    return {
        "durum": UYGUN,
        "kasa": {
            "uzunluk_cm": bed.length_cm,
            "genislik_cm": bed.width_cm,
            "derinlik_cm": bed.depth_cm,
        },
        "yuk": {
            "ad": load.name,
            "uzunluk_cm": load.length_cm,
            "genislik_cm": load.width_cm,
            "yukseklik_cm": load.height_cm,
            "istenen_adet": load.quantity,
            "istiflenebilir": load.stackable,
            "birim_agirlik_kg": load.unit_weight_kg,
        },
        "yerlesim": {
            "secilen_yonelim": layer["yonelim"],
            "sutun": layer["sutun"],
            "satir": layer["satir"],
            "katman_adet": layer["adet"],
            "max_kat": 0,
            # Secilen yonelimde bir birimin kasa boyu/eni dogrultusundaki
            # olculeri -- arayuzdeki yan kesit cizimi bunlari kullanir.
            "birim_boy_cm": layer["birim_boy_cm"],
            "birim_en_cm": layer["birim_en_cm"],
        },
        "kapasite_adet": 0,
        # Hacim ve tonaj kapasiteleri ayri raporlanir: hangisinin bagladigi
        # "kisit" alaninda durur, cunku branda hizasi asimi yalnizca HACIM
        # kapasitesine baglidir.
        "hacim_kapasitesi_adet": 0,
        "tonaj_kapasitesi_adet": None,
        "kisit": "hacim",
        "toplam_agirlik_t": None,
        "tasima_limiti_t": None,
        "sigan_adet": 0,
        "fazlalik_adet": load.quantity,
        "kullanilan_kat": 0,
        "dolu_yukseklik_cm": 0.0,
        "kalan_yukseklik_cm": bed.depth_cm,
        "kalan_adet_kapasitesi": 0,
        "asildi": False,
        "asim_cm": 0.0,
        "asim_baslangic_adet": None,
        "gereken_kat": 0,
        "gereken_yukseklik_cm": 0.0,
        "taban_doluluk_orani": 0.0,
        "hacim_doluluk_orani": 0.0,
        "uyarilar": [],
    }


def plan_load(
    bed: Bed,
    load: Load,
    *,
    payload_limit_t: float | None = None,
) -> dict[str, Any]:
    """Kasaya kac adet yuk sigdigini ve branda hizasinin asilip asilmadigini hesapla.

    ``payload_limit_t`` ve ``load.unit_weight_kg`` birlikte verilirse kapasite
    ayrica agirlikla sinirlanir ve hangi kisitin bagladigi ``kisit`` alaninda
    raporlanir.  Branda hizasi asimi her zaman **hacim** kapasitesine gore
    hesaplanir: tonaj limiti brandayi degil dorseyi ilgilendirir.

    Donen sozluk arayuze ve JSON ciktisina oldugu gibi verilir; alan adlari
    Turkce'dir cunku dogrudan kullaniciya gosterilir.
    """

    _positive(bed.length_cm, "kasa uzunlugu")
    _positive(bed.width_cm, "kasa genisligi")
    _positive(load.length_cm, "yuk uzunlugu")
    _positive(load.width_cm, "yuk genisligi")
    _positive(load.height_cm, "yuk yuksekligi")
    if isinstance(load.quantity, bool) or not isinstance(load.quantity, int):
        raise PlannerError("adet tam sayi olmali")
    if load.quantity < 1:
        raise PlannerError("adet en az 1 olmali")
    if bed.depth_cm is not None:
        _positive(bed.depth_cm, "kasa derinligi")

    layer = _layer_layout(bed, load)
    result = _sonuc_iskeleti(bed, load, layer)
    per_layer = int(layer["adet"])

    if per_layer <= 0:
        # Yuk tabana hicbir yonelimde sigmiyor; kat hesabinin anlami kalmaz.
        result["durum"] = SIGMIYOR_TABAN
        result["uyarilar"].append("yuk_kasa_tabanina_sigmiyor")
        return result

    depth = bed.depth_cm
    if depth is None:
        # Derinlik bilinmiyorsa tek katman varsayilir ve bu acikca soylenir --
        # sessizce "sinirsiz kat" varsaymak yaniltici olurdu.
        max_layers = 1
        result["uyarilar"].append("derinlik_bilinmiyor_tek_katman_varsayildi")
    elif not load.stackable:
        max_layers = 1 if load.height_cm <= depth + _EPSILON else 0
        result["uyarilar"].append("yuk_istiflenemez_tek_katman")
    else:
        max_layers = _fit_count(depth, load.height_cm)

    result["yerlesim"]["max_kat"] = max_layers

    if max_layers <= 0:
        # Tek bir birim bile branda hizasini asiyor.
        result["durum"] = SIGMIYOR_YUKSEKLIK
        result["gereken_kat"] = 1
        result["gereken_yukseklik_cm"] = round(load.height_cm, 1)
        result["asildi"] = True
        result["asim_cm"] = round(load.height_cm - float(depth), 1)
        result["asim_baslangic_adet"] = 1
        result["uyarilar"].append("tek_birim_branda_hizasini_asiyor")
        return result

    volume_capacity = per_layer * max_layers
    requested = load.quantity

    # Agirlik kisiti: birim agirlik ve tasima limiti birlikte biliniyorsa
    # kapasite ayrica tonajla sinirlanir. Insaat malzemesinde baglayici kisit
    # cogu zaman budur.
    weight_capacity: int | None = None
    unit_weight_kg = load.unit_weight_kg
    if unit_weight_kg is not None:
        _positive(unit_weight_kg, "birim agirlik")
    if payload_limit_t is not None:
        limit_t = _positive(payload_limit_t, "tasima limiti")
        result["tasima_limiti_t"] = limit_t
        if unit_weight_kg is not None:
            weight_capacity = int(floor(limit_t * 1000.0 / unit_weight_kg + _EPSILON))

    capacity = volume_capacity
    if weight_capacity is not None and weight_capacity < volume_capacity:
        capacity = weight_capacity
        result["kisit"] = "tonaj"
        result["uyarilar"].append("kapasite_tonajla_sinirlandi")

    loaded = min(requested, capacity)
    if unit_weight_kg is not None:
        result["toplam_agirlik_t"] = round(loaded * unit_weight_kg / 1000.0, 2)

    # Kat/yukseklik hesaplari HACIM kapasitesine gore yurur; tonaj limiti
    # brandayi degil dorseyi ilgilendirir.
    used_layers = ceil(loaded / per_layer) if loaded else 0
    needed_layers = ceil(requested / per_layer)
    filled_height = used_layers * load.height_cm
    needed_height = needed_layers * load.height_cm

    result["kapasite_adet"] = capacity
    result["hacim_kapasitesi_adet"] = volume_capacity
    result["tonaj_kapasitesi_adet"] = weight_capacity
    result["sigan_adet"] = loaded
    result["fazlalik_adet"] = max(0, requested - capacity)
    result["kullanilan_kat"] = used_layers
    result["dolu_yukseklik_cm"] = round(filled_height, 1)
    result["kalan_adet_kapasitesi"] = capacity - loaded
    result["gereken_kat"] = needed_layers
    result["gereken_yukseklik_cm"] = round(needed_height, 1)

    # Kapasiteyi asan adette kisitin hangisi oldugu onemli: istiflemeye devam
    # etmek branda hizasini asiyorsa bu "asildi"dir ve cm cinsinden olculur.
    # Yuk istiflenemiyorsa ya da derinlik bilinmiyorsa yer yoktur ama branda
    # hizasi asilmis degildir -- ikisini ayni saymak yaniltici olur.
    height_is_binding = depth is not None and load.stackable

    if depth is not None:
        result["kalan_yukseklik_cm"] = round(depth - filled_height, 1)
        result["hacim_doluluk_orani"] = round(
            (loaded * load.length_cm * load.width_cm * load.height_cm)
            / (bed.length_cm * bed.width_cm * depth),
            4,
        )

    if requested > capacity:
        if result["kisit"] == "tonaj":
            # Yer var ama agirlik yetmiyor: branda hizasi asilmis degil.
            result["durum"] = TONAJ_ASIMI
            result["uyarilar"].append(TONAJ_ASIMI)
        elif height_is_binding:
            result["durum"] = ASILDI
            result["asildi"] = True
            result["asim_cm"] = round(needed_height - float(depth), 1)
            result["uyarilar"].append("branda_hizasi_asiliyor")
        else:
            result["durum"] = KAPASITE_YETERSIZ
            result["uyarilar"].append("kapasite_yetersiz")

    if height_is_binding:
        # Kapasite dolduktan sonraki ilk adet branda hizasini asar. Bu her
        # zaman HACIM kapasitesine baglidir, tonaj limitine degil.
        result["asim_baslangic_adet"] = volume_capacity + 1

    result["taban_doluluk_orani"] = round(
        (per_layer * load.length_cm * load.width_cm)
        / (bed.length_cm * bed.width_cm),
        4,
    )
    return result
