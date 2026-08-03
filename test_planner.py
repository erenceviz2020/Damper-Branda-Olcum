"""Yuk yerlestirme hesabinin dogrulamasi -- elle hesaplanmis vakalar.

Calistirmak icin ek bir paket gerekmez:

    .venv\\Scripts\\python test_planner.py

Her vakanin beklenen degeri yorumda elle turetilmistir; hesap degisirse
hangi varsayimin bozuldugu buradan okunur.
"""

from __future__ import annotations

import sys

from src.planner import (
    ASILDI,
    KAPASITE_YETERSIZ,
    SIGMIYOR_TABAN,
    SIGMIYOR_YUKSEKLIK,
    TONAJ_ASIMI,
    UYGUN,
    Bed,
    BulkLoad,
    Load,
    PlannerError,
    plan_bulk_load,
    plan_load,
)

gecen = 0
kalan: list[str] = []


def kontrol(baslik: str, gercek: object, beklenen: object) -> None:
    global gecen
    if gercek == beklenen:
        gecen += 1
    else:
        kalan.append(f"{baslik}: beklenen {beklenen!r}, gelen {gercek!r}")


def bolum(ad: str) -> None:
    print(f"\n--- {ad} ---")


# ---------------------------------------------------------------- temel vaka
# Kasa 700 x 234 x 140, yuk 120 x 80 x 40.
#   duz     : floor(700/120)=5 sutun x floor(234/80)=2 satir = 10
#   cevrilmis: floor(700/80)=8   x floor(234/120)=1          =  8
#   -> duz kazanir, katman 10
#   kat     : floor(140/40) = 3
#   kapasite: 10 x 3 = 30
bolum("temel vaka: 700x234x140 kasa, 120x80x40 yuk, 25 adet")
kasa = Bed(length_cm=700, width_cm=234, depth_cm=140)
sonuc = plan_load(kasa, Load(120, 80, 40, quantity=25))
print(
    f"  yonelim={sonuc['yerlesim']['secilen_yonelim']}"
    f" katman={sonuc['yerlesim']['katman_adet']}"
    f" kat={sonuc['yerlesim']['max_kat']}"
    f" kapasite={sonuc['kapasite_adet']}"
)
kontrol("yonelim", sonuc["yerlesim"]["secilen_yonelim"], "duz")
kontrol("katman adedi", sonuc["yerlesim"]["katman_adet"], 10)
kontrol("max kat", sonuc["yerlesim"]["max_kat"], 3)
kontrol("kapasite", sonuc["kapasite_adet"], 30)
kontrol("durum", sonuc["durum"], UYGUN)
kontrol("sigan", sonuc["sigan_adet"], 25)
kontrol("fazlalik", sonuc["fazlalik_adet"], 0)
# 25 adet -> ceil(25/10) = 3 kat -> 3 x 40 = 120 cm, kalan 140-120 = 20 cm
kontrol("kullanilan kat", sonuc["kullanilan_kat"], 3)
kontrol("dolu yukseklik", sonuc["dolu_yukseklik_cm"], 120.0)
kontrol("kalan yukseklik", sonuc["kalan_yukseklik_cm"], 20.0)
kontrol("kalan kapasite", sonuc["kalan_adet_kapasitesi"], 5)
kontrol("asildi", sonuc["asildi"], False)
kontrol("asim", sonuc["asim_cm"], 0.0)
kontrol("asim baslangici", sonuc["asim_baslangic_adet"], 31)

# ------------------------------------------------------------- branda asimi
# Ayni kasa/yuk, 35 adet istendi. Kapasite 30 -> fazlalik 5.
#   gereken kat = ceil(35/10) = 4 -> 4 x 40 = 160 cm
#   asim = 160 - 140 = 20 cm
bolum("branda hizasi asimi: ayni kasa, 35 adet")
sonuc = plan_load(kasa, Load(120, 80, 40, quantity=35))
print(
    f"  durum={sonuc['durum']} fazlalik={sonuc['fazlalik_adet']}"
    f" gereken_kat={sonuc['gereken_kat']} asim={sonuc['asim_cm']} cm"
)
kontrol("durum", sonuc["durum"], ASILDI)
kontrol("asildi", sonuc["asildi"], True)
kontrol("sigan", sonuc["sigan_adet"], 30)
kontrol("fazlalik", sonuc["fazlalik_adet"], 5)
kontrol("gereken kat", sonuc["gereken_kat"], 4)
kontrol("gereken yukseklik", sonuc["gereken_yukseklik_cm"], 160.0)
kontrol("asim cm", sonuc["asim_cm"], 20.0)
kontrol("uyari", "branda_hizasi_asiliyor" in sonuc["uyarilar"], True)

# ----------------------------------------------------------- dondurme kazanci
# Kasa 700 x 234, yuk 200 x 100.
#   duz     : floor(700/200)=3 x floor(234/100)=2 = 6
#   cevrilmis: floor(700/100)=7 x floor(234/200)=1 = 7  -> cevrilmis kazanir
bolum("dondurme kazanci: 200x100 yuk")
sonuc = plan_load(kasa, Load(200, 100, 50, quantity=5))
print(
    f"  yonelim={sonuc['yerlesim']['secilen_yonelim']}"
    f" katman={sonuc['yerlesim']['katman_adet']}"
)
kontrol("yonelim cevrilmis", sonuc["yerlesim"]["secilen_yonelim"], "cevrilmis")
kontrol("katman adedi", sonuc["yerlesim"]["katman_adet"], 7)

# ------------------------------------------------------------ tam bolunme
# Kayan nokta gurultusu: 700 / 100 tam 7 sutun vermeli, 6 degil.
bolum("tam bolunme (kayan nokta)")
sonuc = plan_load(Bed(700, 200, 120), Load(100, 100, 40, quantity=1))
print(f"  katman={sonuc['yerlesim']['katman_adet']} kat={sonuc['yerlesim']['max_kat']}")
kontrol("7x2 katman", sonuc["yerlesim"]["katman_adet"], 14)
kontrol("3 kat", sonuc["yerlesim"]["max_kat"], 3)

# ------------------------------------------------------------ tabana sigmiyor
bolum("yuk kasa tabanina sigmiyor")
sonuc = plan_load(kasa, Load(800, 300, 40, quantity=1))
print(f"  durum={sonuc['durum']} kapasite={sonuc['kapasite_adet']}")
kontrol("durum", sonuc["durum"], SIGMIYOR_TABAN)
kontrol("kapasite", sonuc["kapasite_adet"], 0)
kontrol("uyari", "yuk_kasa_tabanina_sigmiyor" in sonuc["uyarilar"], True)

# -------------------------------------------------------- tek birim cok yuksek
# Yuk 160 cm, kasa derinligi 140 cm -> tek birim bile 20 cm asiyor.
bolum("tek birim branda hizasini asiyor")
sonuc = plan_load(kasa, Load(100, 100, 160, quantity=1))
print(f"  durum={sonuc['durum']} asim={sonuc['asim_cm']} cm")
kontrol("durum", sonuc["durum"], SIGMIYOR_YUKSEKLIK)
kontrol("asildi", sonuc["asildi"], True)
kontrol("asim cm", sonuc["asim_cm"], 20.0)
kontrol("asim baslangici", sonuc["asim_baslangic_adet"], 1)

# ----------------------------------------------------------- istiflenemez yuk
# Istiflenemez: derinlik 140 / yuk 40 olsa da tek kat, kapasite 10.
# 25 adet sigmiyor AMA kisit yukseklik degil -- istiflemek yasak oldugu icin
# yer yok. Branda hizasi asilmis sayilmaz, asim_cm uretilmez.
bolum("istiflenemez yuk: 25 adet, kapasite 10")
sonuc = plan_load(kasa, Load(120, 80, 40, quantity=25, stackable=False))
print(
    f"  durum={sonuc['durum']} kat={sonuc['yerlesim']['max_kat']}"
    f" kapasite={sonuc['kapasite_adet']} asim={sonuc['asim_cm']}"
)
kontrol("max kat", sonuc["yerlesim"]["max_kat"], 1)
kontrol("kapasite", sonuc["kapasite_adet"], 10)
kontrol("durum", sonuc["durum"], KAPASITE_YETERSIZ)
kontrol("fazlalik", sonuc["fazlalik_adet"], 15)
kontrol("branda asilmadi", sonuc["asildi"], False)
kontrol("asim cm uretilmedi", sonuc["asim_cm"], 0.0)
kontrol("asim baslangici yok", sonuc["asim_baslangic_adet"], None)
kontrol("uyari", "yuk_istiflenemez_tek_katman" in sonuc["uyarilar"], True)

# ------------------------------------------------------------- derinlik yok
bolum("derinlik bilinmiyor: 25 adet, tek katman 10")
sonuc = plan_load(Bed(700, 234, None), Load(120, 80, 40, quantity=25))
print(f"  durum={sonuc['durum']} kapasite={sonuc['kapasite_adet']}")
kontrol("tek katman varsayildi", sonuc["yerlesim"]["max_kat"], 1)
kontrol("kapasite", sonuc["kapasite_adet"], 10)
kontrol("durum", sonuc["durum"], KAPASITE_YETERSIZ)
kontrol("branda asilmadi", sonuc["asildi"], False)
kontrol("asim baslangici yok", sonuc["asim_baslangic_adet"], None)
kontrol(
    "uyari",
    "derinlik_bilinmiyor_tek_katman_varsayildi" in sonuc["uyarilar"],
    True,
)

# --------------------------------------------- derinlik yok ama adet siginca
bolum("derinlik bilinmiyor: 8 adet tek katmana siğiyor")
sonuc = plan_load(Bed(700, 234, None), Load(120, 80, 40, quantity=8))
print(f"  durum={sonuc['durum']} sigan={sonuc['sigan_adet']}")
kontrol("durum uygun", sonuc["durum"], UYGUN)
kontrol("sigan", sonuc["sigan_adet"], 8)
kontrol("fazlalik yok", sonuc["fazlalik_adet"], 0)

# ------------------------------------------------------------- gecersiz girdi
bolum("gecersiz girdiler reddediliyor")
for baslik, cagri in (
    ("sifir uzunluk", lambda: plan_load(Bed(0, 234, 140), Load(1, 1, 1, 1))),
    ("negatif derinlik", lambda: plan_load(Bed(700, 234, -5), Load(1, 1, 1, 1))),
    ("sifir adet", lambda: plan_load(kasa, Load(10, 10, 10, quantity=0))),
    ("ondalik adet", lambda: plan_load(kasa, Load(10, 10, 10, quantity=2.5))),
    ("metin olcu", lambda: plan_load(kasa, Load("120", 80, 40, 1))),
):
    try:
        cagri()
    except PlannerError:
        gecen += 1
        print(f"  {baslik}: reddedildi")
    else:
        kalan.append(f"{baslik}: PlannerError bekleniyordu, hata alinmadi")

# ------------------------------------------------ ayrik yuk + tonaj kisiti
# Cuvalli cimento 50 kg, 60 x 40 x 15 cm, kasa 760 x 250 x 155.
#   cevrilmis: floor(760/40)=19 x floor(250/60)=4 = 76 katman
#   kat      : floor(155/15) = 10  -> hacim kapasitesi 760 torba = 38 ton
#   25 ton limit -> 25000/50 = 500 torba; tonaj baglar.
bolum("ayrik yuk: tonaj limiti kapasiteyi sinirliyor")
kasa_cuval = Bed(760, 250, 155)
cuval = Load(60, 40, 15, quantity=760, name="cimento torbasi", unit_weight_kg=50)
sonuc = plan_load(kasa_cuval, cuval, payload_limit_t=25)
print(
    f"  hacim kapasitesi={sonuc['hacim_kapasitesi_adet']} "
    f"tonaj kapasitesi={sonuc['tonaj_kapasitesi_adet']} "
    f"-> kapasite={sonuc['kapasite_adet']} kisit={sonuc['kisit']}"
)
kontrol("hacim kapasitesi", sonuc["hacim_kapasitesi_adet"], 760)
kontrol("tonaj kapasitesi", sonuc["tonaj_kapasitesi_adet"], 500)
kontrol("etkin kapasite", sonuc["kapasite_adet"], 500)
kontrol("kisit tonaj", sonuc["kisit"], "tonaj")
kontrol("durum", sonuc["durum"], TONAJ_ASIMI)
kontrol("sigan", sonuc["sigan_adet"], 500)
kontrol("fazlalik", sonuc["fazlalik_adet"], 260)
kontrol("toplam agirlik", sonuc["toplam_agirlik_t"], 25.0)
# Branda hizasi asimi HACIM kapasitesine bagli kalmali, tonaja degil.
kontrol("asim baslangici hacimden", sonuc["asim_baslangic_adet"], 761)
kontrol("branda asilmadi", sonuc["asildi"], False)

bolum("ayrik yuk: limit bol, hacim bagliyor")
sonuc = plan_load(kasa_cuval, cuval, payload_limit_t=60)
print(f"  kapasite={sonuc['kapasite_adet']} kisit={sonuc['kisit']}")
kontrol("kapasite hacimden", sonuc["kapasite_adet"], 760)
kontrol("kisit hacim", sonuc["kisit"], "hacim")
kontrol("durum uygun", sonuc["durum"], UYGUN)

bolum("ayrik yuk: birim agirlik yoksa tonaj kisiti uygulanmaz")
sonuc = plan_load(kasa_cuval, Load(60, 40, 15, quantity=760), payload_limit_t=25)
print(f"  kapasite={sonuc['kapasite_adet']} tonaj kapasitesi={sonuc['tonaj_kapasitesi_adet']}")
kontrol("kapasite hacimden", sonuc["kapasite_adet"], 760)
kontrol("tonaj kapasitesi yok", sonuc["tonaj_kapasitesi_adet"], None)
kontrol("agirlik hesaplanmadi", sonuc["toplam_agirlik_t"], None)

# ------------------------------------------------------------- dokme yuk
# Kasa 760 x 250 x 155 -> taban 19.0 m2, hizaya kadar 29.45 m3.
# Kum 1.55 t/m3 -> hizaya kadar 45.6 ton (yasal limitin cok ustu).
bolum("dokme yuk: kasa hacmi ve tonaj kisiti")
kasa_dokme = Bed(760, 250, 155)
sonuc = plan_bulk_load(kasa_dokme, BulkLoad.from_material("kum", requested_tonnage_t=25))
print(
    f"  hizaya kadar {sonuc['hizaya_kadar_hacim_m3']} m3 / "
    f"{sonuc['hizaya_kadar_tonaj_t']} ton | 25 ton -> dolum "
    f"{sonuc['dolum_yuksekligi_cm']} cm, durum={sonuc['durum']}"
)
kontrol("taban alani", sonuc["kasa"]["taban_alani_m2"], 19.0)
kontrol("hizaya kadar hacim", sonuc["hizaya_kadar_hacim_m3"], 29.45)
kontrol("hizaya kadar tonaj", sonuc["hizaya_kadar_tonaj_t"], 45.65)
# 25 t / 1.55 = 16.13 m3 -> 16.13 / 19.0 * 100 = 84.9 cm
kontrol("dolum yuksekligi", sonuc["dolum_yuksekligi_cm"], 84.9)
kontrol("asilmadi", sonuc["asildi"], False)
kontrol("durum", sonuc["durum"], UYGUN)

bolum("dokme yuk: duz dolumda asim")
sonuc = plan_bulk_load(kasa_dokme, BulkLoad.from_material("kum", requested_tonnage_t=50))
print(f"  50 ton -> dolum {sonuc['dolum_yuksekligi_cm']} cm, asim {sonuc['asim_cm']} cm")
kontrol("asildi", sonuc["asildi"], True)
kontrol("durum", sonuc["durum"], ASILDI)

bolum("dokme yuk: tepeleme yukleme brandayi asiyor")
sonuc = plan_bulk_load(
    kasa_dokme, BulkLoad.from_material("kum", requested_tonnage_t=25, heaped=True)
)
print(
    f"  25 ton tepeleme -> dolum {sonuc['dolum_yuksekligi_cm']} cm + tepe "
    f"{sonuc['tepe_yuksekligi_cm']} cm = {sonuc['toplam_yukseklik_cm']} cm, "
    f"asim {sonuc['asim_cm']} cm"
)
# tepe = (250/2) * tan(34) = 125 * 0.6745 = 84.3 cm
kontrol("tepe yuksekligi", sonuc["tepe_yuksekligi_cm"], 84.3)
kontrol("tepeleme asiyor", sonuc["asildi"], True)
kontrol("asim tepelemeden", "asim_tepeleme_yuklemeden" in sonuc["uyarilar"], True)

bolum("dokme yuk: tonaj limiti")
sonuc = plan_bulk_load(
    kasa_dokme, BulkLoad.from_material("kum", requested_tonnage_t=40), payload_limit_t=25
)
print(
    f"  40 ton, limit 25 -> durum={sonuc['durum']} "
    f"yuklenebilir={sonuc['yuklenebilir_tonaj_t']} t kisit={sonuc['kisit']}"
)
kontrol("limit asildi", sonuc["tonaj_limiti_asildi"], True)
kontrol("durum", sonuc["durum"], TONAJ_ASIMI)
# Kasa hacmen 45.65 ton alir ama limit 25 -> baglayici olan tonaj.
kontrol("yuklenebilir tonaj", sonuc["yuklenebilir_tonaj_t"], 25.0)
kontrol("kisit tonaj", sonuc["kisit"], "tonaj")

bolum("dokme yuk: gecersiz girdiler")
for baslik, cagri in (
    ("derinlik yok", lambda: plan_bulk_load(Bed(760, 250, None), BulkLoad(requested_tonnage_t=10))),
    ("tonaj/hacim yok", lambda: plan_bulk_load(kasa_dokme, BulkLoad())),
    ("tanimsiz malzeme", lambda: BulkLoad.from_material("beton", requested_tonnage_t=5)),
):
    try:
        cagri()
    except PlannerError:
        gecen += 1
        print(f"  {baslik}: reddedildi")
    else:
        kalan.append(f"{baslik}: PlannerError bekleniyordu")

# ---------------------------------------------------------------------- ozet
print(f"\n{'=' * 52}")
if kalan:
    print(f"BASARISIZ  {gecen} gecti, {len(kalan)} kaldi")
    for satir in kalan:
        print(f"  - {satir}")
    sys.exit(1)
print(f"TAMAM  {gecen} kontrol gecti")
