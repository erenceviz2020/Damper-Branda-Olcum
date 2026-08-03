# Damper Branda Simülasyonu — v6.3

Kamera karesindeki **açık damper kasasını** segmentasyon modeliyle bulur,
kasa ağzına birebir oturan düz kenarlı bir branda görseli bindirir,
**dorse ile brandanın yaklaşık en/boy ölçüsünü** santimetre olarak çıkarıp
görselin üzerine yazar ve **dorseye kaç adet yük sığdığını, branda hizasının
aşılıp aşılmadığını** hesaplar. Web arayüzü, tek görsel / toplu klasör işleme
ve modeli yeniden eğitme araçları paketin içindedir.

> **v6.2'den farkı:** kasa derinliği tahmini (bölüm 9), yük yerleştirme
> hesabı ve arayüzü (bölüm 10) eklendi; sunucu FastAPI'ye taşındı.
> Örtme geometrisi, model ve doğrulama kapıları **değişmedi** — 17 örnek
> karede aynı 15 kabul / 2 ret sonucu alınır.

---

## 1. Hızlı başlangıç

**Gereken:** Python 3.10 / 3.11 / 3.12 (python.org) ve ilk kurulum için
internet. GPU şart değil — tek görsel CPU'da birkaç saniyede işlenir.

### macOS

1. ZIP'i açın (çift tıklayın).
2. **`BASLAT_MAC.command`** dosyasına **sağ tıklayın → Aç** → çıkan uyarıda
   yine **Aç**'a basın.
   > İlk açılışta **mutlaka sağ tık → Aç** yapın. Doğrudan çift tıklarsanız
   > macOS "geliştirici doğrulanamadı" diyerek engeller — dosyada sorun
   > olduğu anlamına gelmez, internetten indirilen her betiğe bunu yapar.
   > Bir kez izin verdikten sonra çift tıklama çalışır.
3. Terminal penceresi açılır, ilk seferde sanal ortamı (`.venv`) kurup
   paketleri indirir (birkaç dakika). Sonra tarayıcıda
   `http://127.0.0.1:8000` kendiliğinden açılır.

Çalışmazsa (nadiren, izin bitleri kaybolduysa) Terminal'de:

```bash
cd "BU_KLASORUN_YOLU"
chmod +x BASLAT_MAC.command
./BASLAT_MAC.command
```

**Apple Silicon (M1/M2/M3/M4) ve Intel Mac'in ikisi de desteklenir.**
Intel Mac'te PyTorch otomatik olarak 2.2.2 sürümüne sabitlenir (Intel Mac
için daha yenisi yayımlanmıyor); Apple Silicon'da güncel sürüm kurulur.

### Windows

```
BASLAT_WINDOWS.cmd
```

Aynı şekilde ilk çalıştırmada ortamı kurar ve tarayıcıyı açar.

### Kullanım

Görseli sürükleyip bırakın **ya da** tıklayıp seçin — **örtü otomatik
uygulanır, ayrıca bir düğmeye basmanız gerekmez.** Soldaki alanda orijinal,
sağdaki alanda örtülmüş hali görünür. "Yeniden Uygula" düğmesi yalnızca aynı
görseli tekrar işlemek için vardır.

Ölçüler çıktıktan sonra soldaki formdan yükleyeceğiniz yükün ölçülerini ve
adedini girip **Onayla**'ya basın: kaç adet sığdığı ve branda hizasının
aşılıp aşılmadığı hesaplanır (bölüm 10).

Etkileşimli API dokümantasyonu: `http://127.0.0.1:8000/docs`

### Komut satırından toplu işleme

```
.venv\Scripts\python infer.py "GORUNTU_KLASORU"
```

Sonuçlar: `outputs/` (kabul edilen kareler), `failed/` (reddedilenler),
`reports/` (kare başına JSON + `summary.json`).

---

## 2. Paketle gelen örnekler

| Klasör / dosya | İçerik |
|---|---|
| `ornek_girdiler/` | 17 ham kamera karesi |
| `ornek_ciktilar/` | Bunların 15'inin öncesi/sonrası görselleri — "sonrası" karelerinde en/boy ölçüsü de çizilidir (bölüm 9) |
| `ornek_ciktilar/yuk_yerlesimi_*.svg` / `.json` | Yük yerleşiminin taşan ve taşmayan örnek çıktıları (bölüm 10) |
| `ornek_branda_koordinatlari.json` | İlk 14 karenin branda köşe koordinatları + ölçüleri (bkz. bölüm 8) |

`13–15` numaralı örnekler kadrajın sağ kenarına yakın park etmiş kamyonlar —
bölüm 4'teki kenar payı ölçümünün örneklediği durum.

Kendiniz tekrarlamak için:

```
.venv\Scripts\python infer.py ornek_girdiler
```

17 kareden 15'i kabul edilir, 2'si reddedilir. **Ret bir hata değildir** —
bkz. bölüm 4.

---

## 3. Nasıl çalışıyor?

```
görüntü
  └─> YOLOv8-seg (weights/dumper_seg_cam6_v6.pt) ── kasa ağzı maskesi
        └─> geometri kapıları (kırpık / uzak / şüpheli kareler elenir)
              └─> duvar-fit dörtgen (4 düz kenar, kasa duvarlarına oturur)
                    └─> perspektifli branda dokusu + kontur  ──> çıktı
```

**Fail-closed tasarım:** emin olunamayan hiçbir kare örtülmez. Sistem yanlış
bir yere branda çizmektense kareyi reddeder.

### Modelin skorları

150 epoch, 960 px eğitim (RTX 4060): maske **mAP50 = 0.977**,
**mAP50-95 = 0.754**. Veri: 306 train / 57 val kare.

### Kenar hizası (2026-07-26'da düzeltildi)

Branda artık kasayı *çevrelemiyor*, duvarın **üzerine oturuyor**. Elle
çizilmiş referans etikete karşı ölçüm:

| ayar | IoU | ortalama sapma |
|---|---|---|
| eski (çevreleyen dörtgen) | 0.897 | +12.1 px |
| **mevcut (duvara fit)** | **0.953** | **+1.4 px** |

81 karelik doğrulamada: 62 kabul, hepsi duvar-fit, maske kapsaması ≥ 0.9918,
0 hata.

---

## 4. Kareler neden reddediliyor?

Tipik bir sette karelerin ~%20'si reddedilir ve bu **beklenen** davranıştır:

| Sebep | Anlamı |
|---|---|
| `no_instance_masks` | Kadrajda açık damper yok (boş platform, kamyon yok) |
| `hard_constraints_failed` | Kasa kadraj kenarına çok yakın / kırpık — kamyon henüz park etmemiş |
| `all_candidates_rejected` | Tespit var ama geometri kapılarından geçemedi (kırpık, katlı branda destesi, örtme sürecinde) |

Canlı akışta kamyon tam park ettiğinde aynı araç örtülür. Reddedilen
kareler `failed/` altına maske hata ayıklama görseliyle birlikte yazılır.

### Kenar payı kapısı (2026-07-28'de kalibre edildi)

`min_bbox_edge_margin_px`, kasanın kutusunun kadraj kenarına en az kaç piksel
uzak durması gerektiğini belirler; amacı kadraja girip çıkan **kırpık**
kasaları elemek. Değer 810 kare üzerinde ölçüldü:

| Durum | Kenar payı | Karar |
|---|---|---|
| Kasa gerçekten kadrajdan taşıyor | 0–7 px | reddet |
| Kasa tamamen görünür, sadece sağa/sola kaymış park etmiş | 13–39 px | **kabul et** |

Aradaki boşluk temiz olduğu için eşik **12 px**. Önceki 40 px değeri kaymış
park eden 55 tam görünür kareyi haksız reddediyordu (kabul %79.1 → %85.9;
696/696 duvar-fit dörtgen, yedek stratejiye düşen yok, maske kapsaması
min 0.9805 / medyan 0.9984).

Kapıları daha da gevşetmek isterseniz `config.yaml` → `segmentation.filters`
(`min_bbox_edge_margin_px`, `max_center_distance`). **Uyarı:** 12 px'in altına
inmek kırpık kamyonlarda yanlış örtme riskini gerçekten artırır — 7 px'te
kırpık kasalar başlıyor.

---

## 5. Önemli config ayarları

Tümü `config.yaml` içinde, satır satır Türkçe açıklamalı.

| Ayar | Varsayılan | Ne yapar |
|---|---|---|
| `segmentation.model_path` | `weights/dumper_seg_cam6_v6.pt` | Kullanılan model |
| `segmentation.imgsz` | 960 | Çıkarım çözünürlüğü (model 960'ta eğitildi) |
| `render.coverage_mode` | `quad` | `quad` = düz kenarlı dörtgen, `mask` = maskeye birebir kırpma |
| `render.quad_edge_quantile` | 0.40 | Her kenarın duvara göre yeri. 1.0 = kasayı çevreler, düşük = duvara oturur |
| `render.quad_fit_ends` | `true` | Uç kenarları da duvara fit eder (perspektifte uç eğik görünür) |
| `render.quad_clip_to_mask` | `false` | `true` yapılırsa düz kenar bozulur, maskenin dalgalı pikseline iner |
| `render.min_mask_coverage` | 0.98 | Bu orandan az örtülen kare hata sayılır |
| `measurement.pixels_per_meter` | `null` | m² için kalibrasyon — bkz. aşağı |
| `measurement.dimensions.calibration` | `bed_width` | En/boy ölçümünün dayanağı — bkz. bölüm 9 |
| `measurement.dimensions.reference_bed_width_cm` | 234 | Kasa ağzı referans genişliği (cetvel) |
| `measurement.dimensions.wall_thickness_cm` | 8 | Dorse dış ölçüsü için kenar payı |
| `measurement.dimensions.depth_estimate` | tablo | Boya göre kasa derinliği tahmini — bkz. bölüm 9 |
| `measurement.annotation.enabled` | `true` | Ölçüleri çıktı görseline çizer |

> **Web arayüzü config'i açılışta okur.** `config.yaml`'ı değiştirdikten
> sonra sunucuyu kapatıp yeniden başlatın.

### m² hesabı

Şu an `pixels_per_meter: null` olduğu için alan **piksel²** raporlanır.
Metrekare için: kadrajda gerçek uzunluğu bilinen bir referans seçin
(kantar platformu ideal), piksel uzunluğunu ölçün ve
`pixels_per_meter = piksel / metre` yazın.
Örnek: platform görüntüde 1650 px, gerçekte 18 m → `91.7`.

---

## 6. Modeli yeniden eğitmek

Ayrıntılı akış: **`EGITIM_REHBERI.md`**

**macOS:**

```bash
./KURULUM_EGITIM.command                  # .venv-train kurar + cihazı doğrular
.venv-train/bin/python train_seg.py --data-dir veri --epochs 10
```

**Windows:**

```
KURULUM_EGITIM.cmd
.venv-train\Scripts\python train_seg.py --data-dir veri
```

Eğitim, paketteki v6 modeli üzerine ince ayar yapar ve sonucu
`weights/dumper_seg_cam6_v7.pt` olarak yazar — **v6 ezilmez.**

### Mac'te eğitim hakkında

- Apple Silicon'da (M1/M2/M3/M4) `train_seg.py` GPU'yu (**mps**) otomatik
  seçer. Cihazı elle vermek için: `--device mps` / `--device cpu`
- `--batch -1` (AutoBatch) **yalnızca NVIDIA GPU'da** çalışır. Mac'te script
  otomatik olarak `batch=4` seçer. Bellek hatası alırsanız `--batch 2`.
- Mac GPU'su NVIDIA'ya göre belirgin yavaştır. Referans: v6 modeli RTX 4060'ta
  150 epoch / 960 px ile eğitildi. **Önce `--epochs 10` ile süreyi ölçün**,
  sonra tam eğitime karar verin.
- Intel Mac'te GPU hızlandırma yoktur, eğitim CPU'da yapılır — pratikte çok
  uzun sürer. Bu durumda bir CUDA'lı makine veya bulut GPU önerilir.

**Bu pakette veri seti yoktur.** Etiketleme/veri hazırlama araçları
(`sec_negatif.py`, `on_etiket.py`, `incele.py`, `onayla.py`,
`etiket_cevir.py`) dahildir; veri setini bu akışla kendiniz oluşturursunuz.

---

## 7. Dosya listesi

**Uygulama**

| Dosya | Görev |
|---|---|
| `BASLAT_MAC.command` | macOS: kurulum + web arayüzünü başlatır (sağ tık → Aç) |
| `BASLAT_WINDOWS.cmd` | Windows: kurulum + web arayüzünü başlatır |
| `web_server.py` | Sunucuyu başlatır (FastAPI + uvicorn) |
| `src/api.py`, `web/` | HTTP rotaları ve tarayıcı arayüzü |
| `src/web_core.py` | Yükleme doğrulaması, artifact yetkilendirme, eşzamanlılık sınırı |
| `src/measure.py` | Yaklaşık en/boy + derinlik tahmini (bölüm 9) |
| `src/annotate.py` | Ölçüleri çıktı görseline çizer |
| `src/planner.py` | Yük yerleştirme hesabı (bölüm 10) |
| `test_planner.py` | Yerleştirme hesabının testleri (`python test_planner.py`) |
| `infer.py` | Komut satırından tek görsel / klasör işleme |
| `ort_qa.py` | Sonuçlardan QA kontak sayfası üretir |
| `branda_json.py` | Branda köşe koordinatlarını JSON olarak dışa aktarır (bölüm 8) |
| `model_json.py` | Modelin bilgilerini JSON model kartı olarak dışa aktarır |
| `config.yaml` | Tüm ayarlar (açıklamalı) |
| `src/` | Boru hattı: segmentasyon, geometri, doğrulama, render |
| `weights/dumper_seg_cam6_v6.pt` | Eğitilmiş model (6.5 MB) |
| `weights/dumper_seg_cam6_v6.json` | Modelin kartı: sınıflar, girdi boyutu, skorlar, hiperparametreler |

**Eğitim / etiketleme**

| Dosya | Görev |
|---|---|
| `KURULUM_EGITIM.command` / `.cmd` | `.venv-train` ortamını kurar (Mac / Windows) |
| `sec_negatif.py` | Ham karelerden boş/kırpık/tam-görünür ayrımı |
| `on_etiket.py` | Modelden labelme taslak poligonu üretir |
| `incele.py` + `INCELE.command` / `.cmd` | Taslakları görsel + QA triaj eder |
| `ETIKETLE.command` / `.cmd` | labelme'yi kurar ve açar |
| `onayla.py` | Temiz etiketleri toplu onaylar |
| `etiket_cevir.py` | labelme JSON → YOLO-seg veri seti |
| `train_seg.py` | Eğitim |
| `kiyasla.py` | İki modeli yan yana kıyaslar |

---

## 8. Brandayı kendi tarafınızda çizmek (JSON çıktısı)

Bu paket brandayı çizilmiş PNG olarak üretir. Brandayı **kendi uygulamanızda**
(başka bir dilde, başka bir arayüzde) çizmek isterseniz, gereken tek şey
brandanın oturduğu **dörtgenin dört köşesidir**:

```
python branda_json.py ornek_girdiler --cikti branda.json
```

Paketle birlikte hazır bir örnek de gelir: **`ornek_branda_koordinatlari.json`**
(14 örnek karenin sonucu, 12 kabul + 2 ret).

```json
{
  "surum": 2,
  "koordinat_sistemi": "piksel, sol-ust (0,0), x saga, y asagi",
  "nokta_sirasi": "sol-ust, sag-ust, sag-alt, sol-alt (saat yonu)",
  "kareler": [
    {
      "image": "cam6_20260717_103013_421.jpg",
      "status": "accepted",
      "reason": null,
      "image_size": { "width": 1920, "height": 1080 },
      "confidence": 0.9294,
      "tarp_polygon": [
        [503.92, 280.06],
        [1662.03, 324.82],
        [1759.93, 639.72],
        [475.00, 737.85]
      ],
      "area_px": 472841.25,
      "area_m2": null,
      "mask_coverage_ratio": 0.9977,
      "strategy": "wall_fit_quadrilateral",
      "olcu": {
        "hesaplandi": true,
        "dorse_uzunluk_cm": 760,
        "dorse_genislik_cm": 250,
        "branda_uzunluk_cm": 745,
        "branda_genislik_cm": 234,
        "guven": "yuksek",
        "kalibrasyon": "bed_width",
        "olculen": { "uzunluk": true, "genislik": false },
        "sebep": null
      }
    }
  ]
}
```

| Alan | Anlamı |
|---|---|
| `tarp_polygon` | **Brandanın dört köşesi.** Orijinal görüntü çözünürlüğünde, piksel. Ölçekleme yapmayın — `image_size` ile birebir aynı sistemde |
| `status` | `accepted` / `rejected` / `error`. **Ret'te `tarp_polygon` null olur** — sistem fail-closed, emin olmadığı kareye branda çizmez (bölüm 4) |
| `confidence` | Modelin tespit güveni (0–1) |
| `area_px` / `area_m2` | Örtülen alan. `area_m2`, `config.yaml` → `measurement.pixels_per_meter` doldurulunca hesaplanır (bölüm 5) |
| `strategy` | `wall_fit_quadrilateral` = dörtgen kasa duvarlarına fit edildi |
| `olcu` | **Yaklaşık en/boy (cm).** Üretilemediyse `hesaplandi: false` olur, sayılar null gelir, `sebep` nedenini söyler. `olculen`, hangi değerin gerçekten ölçüldüğünü belirtir — varsayılan kalibrasyonda genişlik referanstır. Ayrıntı: bölüm 9 |

Dört köşe elinizde olduğunda branda dokusunu bu dörtgene **perspektif
dönüşümüyle** yerleştirirsiniz (OpenCV'de `getPerspectiveTransform` +
`warpPerspective`; tarayıcıda CSS `matrix3d` ya da canvas/WebGL). Bu paketin
kendi render'ı da tam olarak bunu yapar — bkz. `src/overlay.py`.

> Kare başına tam teşhis verisi (maske poligonu, aday skorları, geometri
> kapılarının kararları) `reports/*.json` altında durur — ~25 KB/kare.
> `branda_json.py` ondan yalnızca entegrasyon için gerekli alanları süzer.

Modelin künyesini (sınıf listesi, girdi boyutu, mAP skorları, eğitim
hiperparametreleri) ayrıca **`weights/dumper_seg_cam6_v6.json`** dosyasında
bulabilirsiniz; `python model_json.py` ile yeniden üretilir.

---

## 9. En/boy ölçümü (v6.2)

Kabul edilen her karede **dorse** ve **branda** için uzunluk/genişlik
santimetre olarak raporlanır; değerler çıktı görselinin üzerine de çizilir.

```
DORSE   boy 760 cm   en 250 cm
BRANDA  boy 745 cm   en 234 cm
yaklasik olcum - guven: yuksek
```

**Bu ölçüm yaklaşıktır.** Tek kameradan, tek görüntüden birebir doğru sonuç
alınamaz — aşağıda hata kaynakları tek tek yazıldı. Ölçü, teklif/ön
değerlendirme için kullanılmalı; kesim ölçüsü olarak doğrudan kullanılmamalı.

### Nasıl hesaplanıyor?

1. Brandanın oturduğu dörtgenin dört köşesi alınır (bölüm 8'deki
   `tarp_polygon` — kasa duvarlarına fit edilmiş dörtgen).
2. Karşılıklı kenarların **harmonik ortalaması** alınır. Perspektifte
   karşılıklı iki kenar z₁ ve z₂ derinliğindeyse izdüşüm uzunlukları
   fW/z₁ ve fW/z₂ olur; bunların harmonik ortalaması tam olarak
   2fW/(z₁+z₂) = fW/z_ort, yani **ortalama derinlikteki** ölçüdür. Uzun
   kenarlar da z₁'den z₂'ye uzandığı için en ve boy aynı derinlikte
   kıyaslanmış olur. (Aritmetik ortalamaya göre fark: örnek karelerde
   medyan %3.3, en fazla %4.9.)
3. Piksel → santimetre çevrimi kalibrasyonla yapılır (aşağı).
4. Dorse dış ölçüsü = ölçülen kasa ağzı + her kenardan `wall_thickness_cm`.
   Model kasa ağzını görür, şasi/çamurluk hattını **görmez** — dorse dış
   ölçüsü bu yüzden ölçülmez, bu payla türetilir.

### Kalibrasyon: neden genişlik referans alınıyor?

Varsayılan `calibration: bed_width`. Kasa ağzının genişliği cetvel kabul
edilir (`reference_bed_width_cm`, varsayılan 234 cm), **boy ölçülür**.

Sebep: dorse genişliği mevzuatla sınırlı (≤ 255 cm) ve sahada pratikte tek
tip; uzunluk ise araçtan araca değişen bilinmeyendir. Genişliği cetvel
yapmak, ölçümü **kameranın uzaklığından ve kasanın yerden yüksekliğinden
tamamen bağımsız** hale getirir ve hiç saha ölçümü gerektirmez.

Alternatif `calibration: pixels_per_meter`: kadrajda gerçek uzunluğu bilinen
bir referanstan (kantar platformu) bir kez kalibre edilir, boy ve en'in
ikisi de ölçülür. **Dikkat:** kasa ağzı yerden ~2-3 m yüksektedir, yani
kameraya yerdeki referanstan daha yakındır ve büyük görünür. Yer
düzleminden alınmış ham bir ölçek kasayı olduğundan büyük ölçer; ölçeğin
kasa ağzı yüksekliğinde kalibre edilmesi gerekir.

### Hata kaynakları

| Kaynak | Etkisi | Ne yapılabilir |
|---|---|---|
| Referans genişlik hatası | Boya **oranlı** yansır: %4 hata → %4 hata | Sahadaki araç tipinin gerçek genişliğini ölçüp `reference_bed_width_cm`'e yazın |
| Geniş açılı objektif (fisheye) | Kadrajın kenarına yakın araç sıkışık görünür; konuma göre değişen sistematik sapma | Kamera lens kalibrasyonu + undistort (bu paketin dışında; en büyük iyileştirme potansiyeli burada) |
| Eğik bakış | Karşılıklı kenarlar farklı uzunlukta görünür; harmonik ortalama bunu yaklaşık düzeltir | Kamerayı daha dik konumlandırmak |
| Kasa ağzı ≠ dorse dış hattı | Dorse ölçüsü sabit payla türetilir | Şasi hattını da tanıyan ikinci bir sınıf ekleyip modeli yeniden eğitmek (bölüm 6) |
| Maske hatası | Yanlış dörtgen → yanlış ölçü | Ölçü, makul aralık dışına düşerse üretilmez (aşağı) |

### Güven etiketi ve fail-closed davranış

Karşılıklı kenarlar arasındaki bağıl sapma raporlanır ve **yüksek / orta /
düşük** güven etiketine çevrilir. Eşikler bu kameranın 15 kabul edilmiş
örnek karesinde ölçüldü:

| | medyan | en fazla | `high` eşiği | `medium` eşiği |
|---|---|---|---|---|
| uzun kenar sapması | 0.089 | 0.134 | 0.20 | 0.30 |
| kısa kenar sapması | 0.363 | 0.433 | 0.55 | 0.70 |

Kısa kenarların doğal olarak çok daha ayrık olması geniş açılı objektifin
sonucudur, **kusur değildir** — bu yüzden iki eksenin eşiği ayrıdır. Eşiği
aşan kare, bu kamera için *alışılmadık* duruyor demektir (kadraj kenarına
kaymış araç, yarım kalmış maske).

Boru hattının geri kalanı gibi ölçüm de fail-closed çalışır: ölçülen dorse
boyu `min/max_plausible_bed_length_cm` aralığının dışına düşerse **sayı
üretilmez**, arayüz ölçü bloğunu göstermez ve görsele ölçü çizgisi
çizilmez. Reddedilen karede de ölçü yoktur.

### Örnek karelerde ölçülen değerler

17 örnek karenin 15'i kabul edilir; ölçülen dorse boyu **580–760 cm**
(medyan 705 cm), hepsi `yüksek` güven. Kendiniz tekrarlamak için:

```
.venv\Scripts\python infer.py ornek_girdiler
```

### Kasa derinliği (v6.3) — ölçülmez, tahmin edilir

Derinlik en/boy gibi ölçülemez. Ölçüm brandanın dörtgeninden çıkıyor; o
dörtgen kasanın **ağzı**, yani üst düzlemi. Derinliği görüntüden çıkarmak
için kasanın **dibini** de görmek gerekir; örnek karelerde kasalar dolu
(mıcır, kömür), boş olanlarda ise dip gölge ve katlı branda yüzünden
güvenilir bir kenar vermiyor.

Bu yüzden derinlik **sınıflandırılır**: ölçülen boy hangi aralığa düşüyorsa
o sınıfın tipik derinliği verilir (`config.yaml` →
`measurement.dimensions.depth_estimate`).

| Ölçülen boy | Tahmin | Tipik araç |
|---|---|---|
| ≤ 450 cm | 90 cm | kısa kamyon kasası |
| ≤ 600 cm | 120 cm | |
| ≤ 750 cm | 140 cm | tipik havuz tipi dorse |
| ≤ 1600 cm | 155 cm | uzun dorse |

**Hata payı ±20-25 cm.** Rapor ve JSON'da kaynak alanı
(`depth_source: estimated_from_length`) bu değerin ölçülmediğini söyler;
arayüzde alanın yanında **tahmin** rozeti çıkar ve kullanıcı düzeltebilir.
Yük hesabı doğrudan bu sayıya dayandığı için, biliniyorsa gerçek derinliğin
girilmesi sonucu belirgin şekilde iyileştirir.

Gerçek ölçüm isteniyorsa: kasa dibini/yan panelini tanıyan ikinci bir
segmentasyon sınıfı etiketlenip model yeniden eğitilmeli (bölüm 6) ve
sahada bir kez bilinen derinlikte bir araçla kalibrasyon yapılmalı. Ayrı bir
faz; bu pakete dahil değil.

### Kapatmak

`config.yaml` → `measurement.dimensions.enabled: false` ölçümü tamamen
kapatır; `measurement.annotation.enabled: false` ölçümü sürdürür ama
görsele çizmez (rapor ve arayüzde görünmeye devam eder).
`depth_estimate.enabled: false` yalnızca derinlik tahminini kapatır.

---

## 10. Yük yerleştirme (v6.3)

Arayüzde dorse ölçüleri ölçümden **ön dolu** gelir (düzenlenebilir), altına
yüklenecek yük girilir. Sistem ne kadarının sığdığını, **branda hizasının
aşılıp aşılmadığını** ve aşılıyorsa kaç santimetre aştığını hesaplar.

### Yük tipi — hesaplama yöntemini bu belirler

İnşaat malzemesi iki farklı biçimde gelir ve hesabı tamamen farklıdır.
Kullanıcı arayüzden seçer, sistem varsaymaz:

| Yük tipi | Örnek | Girdiler | Hesap |
|---|---|---|---|
| **Ayrık birim** | çuvallı çimento, tuğla, briket, fayans, paletli yük | en × boy × yükseklik, adet, istiflenebilir mi, birim ağırlık | Izgara istifleme |
| **Dökme** | kum, çakıl, mıcır, dökme çimento, toprak | malzeme, tonaj **ya da** m³, tepeleme mi | Hacim + doğal şev açısı |

Dökme seçildiğinde malzemenin yoğunluğu ve doğal şev açısı tablodan gelir
(`src/planner.py` → `MALZEMELER`, `GET /api/materials` ile de okunabilir);
kullanıcı ezberden sayı girmez. Dökme hesabı kasa derinliğini **zorunlu**
kılar — hacim ona dayanır.

### "Branda hizası" ne demek?

Branda kasa duvarının **üstüne** oturur, yani branda hizası = kasa ağzı
düzlemi. Hesabın tek kısıtı budur:

```
istif yüksekliği ≤ kasa derinliği
```

### Taşıma limiti (tonaj) — opsiyonel ama önemli

**İnşaat malzemesinde bağlayıcı kısıt genelde branda hizası değil, ağırlıktır.**
Örnek: 760 × 250 × 155 cm kasa hacmen 45,6 ton kum alır; 50 kg'lık çuvaldan
760 adet (38 ton) sığar. İkisi de yasal taşıma limitinin çok üstüdür.

Arayüzdeki **"Dorse taşıma kapasitesi (ton)"** alanı boş bırakılabilir —
o zaman hiçbir davranış değişmez. Doldurulursa kapasite ayrıca ağırlıkla
sınırlanır ve hangi kısıtın bağladığı `kisit` alanında raporlanır
(`hacim` / `tonaj`).

Ayrık birimde bunun çalışması için **birim ağırlık** da girilmelidir; sadece
biri girilirse ağırlık kısıtı uygulanmaz.

> **Branda hizası aşımı her zaman HACİM kapasitesine göre hesaplanır.** Tonaj
> limiti dorseyi ilgilendirir, brandayı değil — bu yüzden
> `asim_baslangic_adet` tonajdan değil `hacim_kapasitesi_adet`'ten türer.

25 ton limitle yukarıdaki çuval örneği: hacmen 760, ağırlıkça 500 → kapasite
**500 torba**, kısıt `tonaj`, branda hizası aşılmıyor. Arayüzde ağırlıkla
elenen kısım çizimde kesikli sarıyla ayrılır (kırmızı değil — brandayı
aşmıyor, sadece taşınamıyor).

### Ayrık birim: yerleştirme modeli

Izgara istifleme. Bir katmanda yükler tek yönelimde satır/sütun dizilir; iki
yönelim (düz ve 90° çevrilmiş) denenip çok alan seçilir. Katmanlar üst üste
yığılır.

```
düz       : ⌊kasa_boy / yük_boy⌋ × ⌊kasa_en / yük_en⌋
çevrilmiş : ⌊kasa_boy / yük_en⌋ × ⌊kasa_en / yük_boy⌋
katman    = büyük olan
kat       = ⌊kasa_derinlik / yük_yükseklik⌋      (istiflenemezse 1)
kapasite  = katman × kat
```

**Bilinçli sınır:** bir katmanda karışık yönelim (bir kısmı düz, kalan şeride
çevrilmiş) hesaba katılmaz — gerçek kapasite bazen birkaç adet daha fazla
olabilir. Tercih, sonucun denetlenebilir olmasından yana: "6 × 3 dizilim ×
3 kat" elle doğrulanabilir, bin-packing çözücüsünün çıktısı doğrulanamaz.

### Çıktılar

| Alan | Anlamı |
|---|---|
| `kapasite_adet` | Kasaya toplam kaç adet sığar |
| `sigan_adet` / `fazlalik_adet` | Yerleşen / dışarıda kalan adet |
| `asildi`, `asim_cm` | Branda hizası aşıldı mı, kaç cm |
| `asim_baslangic_adet` | Kaçıncı adetten itibaren hiza aşılır |
| `kullanilan_kat`, `dolu_yukseklik_cm` | Kaç kat çıkıldı, istif kaç cm |
| `kalan_yukseklik_cm`, `kalan_adet_kapasitesi` | Branda hizasına kalan boşluk |
| `taban_doluluk_orani`, `hacim_doluluk_orani` | Doluluk oranları |
| `durum` | `uygun` · `asildi` · `kapasite_yetersiz` · `sigmiyor_taban` · `sigmiyor_yukseklik` |

`asildi`, `kapasite_yetersiz` ve `tonaj_limiti_asildi` **ayrı** durumlardır:

- `asildi` — kısıt yükseklik; istiflemeye devam etmek brandayı aşardı, `asim_cm` anlamlıdır
- `kapasite_yetersiz` — yük istiflenemiyor ya da derinlik girilmemiş; yer yok ama branda aşılmıyor
- `tonaj_limiti_asildi` — yer var, ağırlık yetmiyor; branda hizasıyla ilgisi yok

Üçünü aynı saymak yanıltıcı olurdu: kullanıcı "brandayı mı aşıyorum yoksa
ağırlık mı yetmiyor" sorusunun cevabını farklı bir işlemle çözer.

### Dökme yük: hesap

```
taban alanı        = kasa_boy × kasa_en
hizaya kadar hacim = taban alanı × kasa_derinlik
istenen hacim      = tonaj / yoğunluk        (m³ girildiyse doğrudan)
düz dolum yüksek.  = istenen hacim / taban alanı
```

**Tepeleme yükleme** işaretlenirse malzeme kasa ağzının üzerinde doğal şev
açısıyla bir sırt oluşturur:

```
tepe yüksekliği = (kasa_en / 2) × tan(şev açısı)
```

Kum için (şev açısı 34°, en 250 cm) bu **84 cm** eder. Yani 25 ton kum düz
doldurulunca 85 cm'de kalıp hizanın 70 cm altında olsa bile, tepeleme
yüklenirse hiza **14 cm aşılır**. Dökmede brandayı aşan şey genelde doldurma
değil, tepelemedir — rapor bunu `asim_tepeleme_yuklemeden` uyarısıyla ayırt
eder.

Sırt hacmi uçları kapalı prizma yerine düz prizma olarak alınır; bu gerçek
hacmi biraz **fazla** gösterir — branda planlamasında güvenli yön budur.

| Malzeme | Yoğunluk (t/m³) | Şev açısı |
|---|---|---|
| Kum | 1,55 | 34° |
| Çakıl | 1,60 | 37° |
| Mıcır | 1,50 | 38° |
| Dökme çimento | 1,45 | 30° |
| Toprak | 1,45 | 35° |

Değerler gevşek (yığında) haldedir; sahada farklıysa `src/planner.py` →
`MALZEMELER` tablosundan değiştirilir ya da API'ye `density_t_m3` /
`repose_angle_deg` geçilerek geçersiz kılınır.

### Arayüzdeki uyarı ve çizim

Yük alanları yazılırken (300 ms gecikmeyle) hesap yenilenir ve aşım varsa
uyarı çıkar — **Onayla'ya basmadan önce** görülür. Onayla, yan kesit çizimini
ve özet panelini açar: kasa kesiti, kesikli **branda hizası**, istif
katmanları ve hizayı aşan kısım kırmızıyla, yanında `+N cm taşıyor` etiketi.

Hesap yalnızca sunucuda (`src/planner.py`) durur; tarayıcıda kopyası yoktur,
bu yüzden ikisi ayrışamaz.

### Örnek çıktılar

İki uç durum, aynı dorse ve aynı yükle — tek fark adet. Görseller uygulamanın
kendi ürettiği çizimdir, elle hazırlanmamıştır.

**Sığıyor — 54 adet** (`ornek_ciktilar/yuk_yerlesimi_tasmayan.svg`)

![Branda hizası aşılmıyor](ornek_ciktilar/yuk_yerlesimi_tasmayan.svg)

3 kat × 18 = 54 adet tam sığıyor; istif 120 cm, branda hizasına **35 cm**
kalıyor. Kesikli yeşil çizgi branda hizası.

**Aşıyor — 60 adet** (`ornek_ciktilar/yuk_yerlesimi_tasan.svg`)

![Branda hizası 5 cm aşılıyor](ornek_ciktilar/yuk_yerlesimi_tasan.svg)

Aynı kasaya 60 adet istendiğinde 4. kat gerekiyor: 4 × 40 = 160 cm, kasa
derinliği 155 cm → **5 cm aşım**. Hizayı aşan katman kırmızı, hiza çizgisi de
kırmızıya dönüyor. 6 adet dışarıda kalıyor; **55. adetten itibaren** hiza aşılır.

Her iki durumun ham API cevabı da pakette:
`ornek_ciktilar/yuk_yerlesimi_tasmayan.json` ve `..._tasan.json`.

### API

`POST /api/plan` — arayüzden bağımsız olarak da kullanılabilir. `yuk_tipi`
hangi hesabın çalışacağını belirler.

**Ayrık birim:**

```json
{
  "yuk_tipi": "ayrik",
  "bed":  { "length_cm": 700, "width_cm": 234, "depth_cm": 140 },
  "load": { "length_cm": 120, "width_cm": 80, "height_cm": 40,
            "quantity": 35, "stackable": true, "unit_weight_kg": 50 },
  "payload_limit_t": 25
}
```

Bu örnek (limit olmadan): katman 5 × 2 = 10, kat 3, kapasite 30 → 35 adet
istendiğinde fazlalık 5, gereken 4 kat = 160 cm, **aşım 20 cm**.

**Dökme:**

```json
{
  "yuk_tipi": "dokme",
  "bed":  { "length_cm": 760, "width_cm": 250, "depth_cm": 155 },
  "bulk": { "material": "kum", "tonnage_t": 25, "heaped": true },
  "payload_limit_t": 25
}
```

Bu örnek: 16,13 m³ → düz dolum 85 cm, tepeleme sırtı +84 cm, **aşım 14,2 cm**.

`payload_limit_t` her iki tipte de opsiyoneldir. `GET /api/materials` tanımlı
malzemeleri ve varsayılan değerlerini döndürür. Etkileşimli API
dokümantasyonu sunucu açıkken `/docs` adresinde.

### Testler

```
.venv\Scripts\python test_planner.py
```

Elle hesaplanmış **89 vakayı** doğrular: temel kapasite, aşım, döndürme
kazancı, tam bölünme (kayan nokta), tabana/yüksekliğe sığmama, istiflenemez
yük, derinliğin bilinmediği durum, tonaj kısıtının kapasiteyi sınırlaması,
dökme hacim/tonaj hesabı, tepeleme aşımı ve geçersiz girdilerin reddi.

---

## 11. Sorun giderme

**macOS: "geliştirici doğrulanamadı" / dosya açılmıyor** — `BASLAT_MAC.command`
üzerine **sağ tık → Aç**, sonra uyarıda **Aç**. Bu, internetten indirilen tüm
betiklerde çıkan standart macOS karantinasıdır. Israrla engellenirse
Terminal'de: `xattr -d com.apple.quarantine BASLAT_MAC.command`

**macOS: "permission denied"** — ZIP'i açan program izin bitlerini
düşürmüştür: `chmod +x BASLAT_MAC.command`

**"Python bulunamadı" — ama Mac'te Python kurulu!** En olası sebep:
makinede yalnızca **Python 3.13 veya üstü** var. Betik bilerek 3.10–3.12
aralığını arar, çünkü sabitlenmiş `numpy 1.26.4` sürümünün 3.13 için hazır
paketi yoktur. Çözüm: python.org/downloads adresinden **3.12** kurun
(3.13'ü silmenize gerek yok, yan yana dururlar). Kontrol: `python3.12 --version`

Windows'ta kurulumda "Add Python to PATH" işaretli olsun.

**Kurulum PyPI'a bağlanamıyor** — iş yeri ağı/proxy engelliyor olabilir.
Test: `curl -I https://pypi.org/simple/`

**Intel Mac'te opencv kurulmuyor** — bu paketin Intel sürümü **macOS 12
(Monterey) ve üstünü** ister. Daha eski bir macOS'ta `requirements.txt`
içindeki `opencv-python-headless==4.10.0.84` satırını
`opencv-python-headless==4.8.1.78` yapın.

**İlk açılış çok uzun sürüyor** — normal; torch + ultralytics indiriliyor.
Apple Silicon'da ~1.5-2 GB, Intel Mac'te ~1 GB. Sonraki açılışlar birkaç
saniyedir.

**Port 8000 dolu** — başka bir uygulama kullanıyor. Kalıcı değişiklik için
`config.yaml` → `web.port`; tek seferlik için:

```
.venv\Scripts\python web_server.py --port 8010
```

**"ModuleNotFoundError: fastapi" / "uvicorn"** — v6.3 ile üç yeni paket geldi
(`fastapi`, `uvicorn`, `python-multipart`). `BASLAT` betikleri bunu kendisi
halleder: kurulum işareti v6.3'te yenilendiği için eski bir `.venv` ilk
açılışta paketleri otomatik tamamlar. Elle kurmak isterseniz:

```
.venv\Scripts\python -m pip install -r requirements.txt
```

**Config değişikliği etkisiz** — web sunucusu config'i açılışta okur,
yeniden başlatın.

**Her kare reddediliyor** — kamera açısı bu modelin eğitildiği açıdan
farklı olabilir. `failed/` altındaki `_mask_debug.png` görsellerine bakın:
model kasayı hiç bulamıyorsa yeniden eğitim gerekir (bölüm 6).
