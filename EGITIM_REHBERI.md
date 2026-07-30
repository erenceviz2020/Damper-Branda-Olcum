# Model Eğitim Rehberi (v6 tabanlı)

Bu rehber, pakette gelen `weights/dumper_seg_cam6_v6.pt` modelini kendi
verinizle **yeniden eğitmek / genişletmek** içindir. Sadece uygulamayı
çalıştıracaksanız buna ihtiyacınız yok — `BASLAT_WINDOWS.cmd` yeterlidir.

## Hedef

Branda, damper kasasının ağzına **milimetrik** oturmalı. İşin iki bacağı var:

1. **Uygulama tarafı (pakette hazır):** kadraja tam girmeyen damperler
   reddediliyor (`min_bbox_edge_margin_px` kapısı) ve branda dörtgeni kasa
   duvarlarına fit ediliyor (`quad_edge_quantile`, `quad_fit_ends`).
2. **Model tarafı (bu rehber):** kenar keskinliği modelin maske kalitesine
   bağlı. Aşağıdaki kurallarla yeniden eğitin.

## Ortam kurulumu

```
KURULUM_EGITIM.cmd
```

`.venv-train` sanal ortamını kurar (GPU'lu CUDA 12.8 veya CPU seçenekli).
Doğrulanmış sürümler: Python 3.11, torch 2.11.0+cu128, ultralytics 8.4.104.
Eğitim GPU olmadan pratik değildir (referans: RTX 4060, 960 px, 150 epoch).

## Veri seti kuralları

- **Pozitif kareler:** kamyon platformda, damperin TAMAMI kadraj içinde,
  hiçbir kenar kırpılmamış olsun. Farklı hizadan çekilmişleri ayıklayın.
- **Etiket kalitesi:** poligonu damper iç duvarlarının üst kenarından
  (kasa ağzından) çizin, köşelerde kestirme yapmayın. Milimetrik hedefte
  etiket hatası doğrudan branda hatasıdır. Şüpheli etiketleri yeniden
  çizmek, yeni görsel eklemekten daha çok kazandırır.
- **Negatif (background) kareler:** kamyonun kadraja girerken/çıkarkenki
  kırpık kareleri veri setine **etiketsiz** ekleyin (`images/` içinde olsun,
  `labels/` içinde `.txt`'si olmasın). Model bu karelerde damper BULMAMAYI
  öğrenir; uygulamadaki kapı ile birlikte çift güvenlik sağlar.
  Önerilen oran: her 3-4 pozitife 1 negatif.

## Klasör düzeni

```
veri/
  images/train/  kare1.jpg ...
  images/val/    kare9.jpg ...
  labels/train/  kare1.txt ...      (YOLO-seg poligon, class 0)
  labels/val/    kare9.txt ...
```

`etiket_cevir.py` bu düzeni sizin için kurar.

## Uçtan uca akış

```
rem 1) Ham karelerden aday seç (boş / kırpık / tam görünür ayrımı)
.venv-train\Scripts\python sec_negatif.py --source "HAM_KARE_KLASORU" --out negatif_aday

rem 2) Mevcut modelle taslak poligon üret
.venv-train\Scripts\python on_etiket.py --manifest negatif_aday\tam_gorunur_pozitif_adaylari.txt

rem 3) Taslakları QA triaj et (hangileri elle düzeltilecek?)
INCELE.cmd

rem 4) İşaretli olanları labelme ile düzelt
ETIKETLE.cmd

rem 5) Yapısal temiz olanları toplu onayla
.venv-train\Scripts\python onayla.py --temiz

rem 6) Onaylananları YOLO veri setine çevir
.venv-train\Scripts\python etiket_cevir.py

rem 7) Eğit
.venv-train\Scripts\python train_seg.py --data-dir veri

rem 8) Eski model ile yenisini yan yana kıyasla
.venv-train\Scripts\python kiyasla.py --kaynak veri\images\val
```

**Not:** Bu pakette veri seti YOKTUR. `etiketleme_yeni/` ve `veri/`
klasörlerini yukarıdaki akış oluşturur.

## Eğitim ayarları

`train_seg.py` %15 doğrulama kümesi ayırır, `dataset.yaml` üretir ve
varsayılan olarak `weights/dumper_seg_cam6_v6.pt` üzerinden fine-tune eder.
Sonucu `weights/dumper_seg_cam6_v7.pt` olarak yazar — **paketteki v6 modeli
ezilmez.** Script içinde hazır gelen önemli seçimler:

- `imgsz 960` — 640'a göre kenar keskinliğini belirgin artırır.
- `mask_ratio 1` + `overlap_mask` — maske kaybı tam çözünürlükte hesaplanır.
- `flipud 0`, `perspective 0` — kamera sabit tepe görünümü; gerçekçi olmayan
  augmentasyon kapalı.
- `close_mosaic 25` — son epoch'lar gerçek kadraj geometrisiyle biter.

Sıfırdan eğitmek için: `--base-model yolov8m-seg.pt`

Eğitim bitince `config.yaml`'da modeli değiştirin:

```yaml
segmentation:
  model_path: weights/dumper_seg_cam6_v7.pt
  imgsz: 960
```

## Referans: v6 modelinin skorları

150 epoch, 960 px, RTX 4060 (2026-07-25):

| metrik | değer |
|---|---|
| Maske mAP50 | 0.977 |
| Maske mAP50-95 | 0.754 |

Veri seti: 306 train (263 pozitif + 43 negatif), 57 val (49 pozitif).

## m² kalibrasyonu (bir kez)

1. Kadrajda gerçek uzunluğu bilinen bir referans seçin (kantar platformu iyi).
2. Bir karede bu referansın piksel uzunluğunu ölçün.
3. `config.yaml` → `measurement.pixels_per_meter: piksel / metre` yazın.
   Örnek: platform görüntüde 1650 px, gerçekte 18 m → `91.7`.
4. Arayüzde branda alanı m² gösterir (kalibrasyonsuz px² gösterir).

## Başarı ölçütü

Doğrulama kümesinde `Mask mAP50-95` değerini takip edin; v6'nın 0.754'ünden
yüksek olmalı. Asıl kabul testi görseldir: `outputs/` altındaki sonuçlarda
branda kenarının kasa iç duvarından taşma/eksik kalma payı gözle
seçilmemeli. 20-30 kareyi elle kontrol edin, `ort_qa.py` kontak sayfası üretir.
