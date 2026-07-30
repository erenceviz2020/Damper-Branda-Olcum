"""Damper segmentasyon modelini yeniden egitir (YOLOv8-seg fine-tune).

Kullanim:
    python train_seg.py --data-dir VERI_KLASORU

VERI_KLASORU duzeni (YOLO segmentasyon formati):
    VERI_KLASORU/
        images/   -> .jpg/.png kareler
        labels/   -> ayni isimli .txt poligon etiketleri (class 0 = acik damper)

Etiketi OLMAYAN goruntuler otomatik olarak "background" (negatif) ornek
olarak kullanilir: kamyonun kadraja tam girmedigi, kasanin kirpildigi veya
bos platform kareleri buraya etiketsiz eklenirse model o karelerde damper
BULMAMAYI ogrenir. Uygulama tarafindaki tam-gorunurluk kapisiyla birlikte
bu, yanlis pozitifleri iki katmanli engeller.

Script veri setini train/val olarak boler, dataset.yaml uretir ve
milimetrik maske kenarlari icin yuksek cozunurluk + tam cozunurluklu maske
kaybiyla (overlap_mask/mask_ratio) egitim yapar.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import shutil
import sys

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Damper YOLOv8-seg egitimi")
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="images/ ve labels/ iceren klasor")
    parser.add_argument("--base-model", default="weights/dumper_seg_cam6_v6.pt",
                        help="Baslangic agirliklari. Varsayilan: paketteki v6 "
                             "modeli uzerine ince ayar. Sifirdan egitim icin "
                             "yolov8m-seg.pt verin")
    parser.add_argument("--imgsz", type=int, default=960,
                        help="Egitim cozunurlugu. 960 kose keskinligini "
                             "640'a gore belirgin artirir")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch", type=int, default=-1,
                        help="-1 = NVIDIA GPU'da otomatik. Mac (MPS) ve CPU'da "
                             "AutoBatch calismaz; -1 birakilirsa guvenli bir "
                             "deger secilir")
    parser.add_argument("--device", default=None,
                        help="cuda / mps / cpu / 0. Bos birakilirsa otomatik "
                             "secilir (Apple Silicon'da mps)")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", default="runs/damper_seg")
    parser.add_argument("--name", default="v7_milimetrik")
    parser.add_argument("--cikti", type=Path,
                        default=Path("weights/dumper_seg_cam6_v7.pt"),
                        help="En iyi agirliklarin kopyalanacagi hedef. "
                             "Varsayilan v7: paketteki v6 modeli EZILMEZ")
    return parser


def split_dataset(data_dir: Path, work_dir: Path, val_ratio: float, seed: int) -> Path:
    images_dir = data_dir / "images"
    labels_dir = data_dir / "labels"
    if not images_dir.is_dir():
        sys.exit(f"HATA: {images_dir} bulunamadi")

    # Veri zaten train/val olarak bolunmusse (or. oturum bazli kurasyonlu
    # bolmeler) rastgele bolme YAPILMAZ; mevcut yapi oldugu gibi kullanilir.
    # Ayni oturumun saniye-arasi kareleri rastgele bolmede train/val'a
    # sizarak dogrulama metrigini sisirir.
    if (images_dir / "train").is_dir() and (images_dir / "val").is_dir():
        for split in ("train", "val"):
            split_images = [
                p for p in (images_dir / split).iterdir()
                if p.suffix.lower() in IMAGE_EXTENSIONS
            ]
            split_labels_dir = labels_dir / split
            labeled = sum(
                1 for p in split_images
                if (split_labels_dir / f"{p.stem}.txt").is_file()
            )
            print(
                f"Hazir bolme kullaniliyor - {split}: {len(split_images)} goruntu "
                f"({labeled} etiketli, {len(split_images) - labeled} background)"
            )
        dataset_yaml = data_dir / "dataset.yaml"
        dataset_yaml.write_text(
            f"path: {data_dir.resolve().as_posix()}\n"
            "train: images/train\n"
            "val: images/val\n"
            "names:\n"
            "  0: acik_damper\n",
            encoding="utf-8",
        )
        return dataset_yaml
    images = sorted(
        path for path in images_dir.iterdir()
        if path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if len(images) < 20:
        sys.exit(f"HATA: en az 20 goruntu gerekli, {len(images)} bulundu")

    labeled = [p for p in images if (labels_dir / f"{p.stem}.txt").is_file()]
    background = [p for p in images if p not in set(labeled)]
    print(f"Toplam goruntu: {len(images)}")
    print(f"  Etiketli (pozitif): {len(labeled)}")
    print(f"  Etiketsiz (background/negatif): {len(background)}")

    rng = random.Random(seed)
    rng.shuffle(labeled)
    rng.shuffle(background)
    # Pozitif ve negatifler ayri ayri bolunur ki val kumesi dengeli kalsin.
    val_labeled = labeled[: max(1, int(len(labeled) * val_ratio))]
    val_background = background[: int(len(background) * val_ratio)]
    val_set = set(val_labeled) | set(val_background)

    for split in ("train", "val"):
        (work_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (work_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    for image_path in images:
        split = "val" if image_path in val_set else "train"
        shutil.copy2(image_path, work_dir / "images" / split / image_path.name)
        label_path = labels_dir / f"{image_path.stem}.txt"
        if label_path.is_file():
            shutil.copy2(label_path, work_dir / "labels" / split / label_path.name)

    dataset_yaml = work_dir / "dataset.yaml"
    dataset_yaml.write_text(
        f"path: {work_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: acik_damper\n",
        encoding="utf-8",
    )
    print(f"Bolme tamam: train={len(images) - len(val_set)}  val={len(val_set)}")
    return dataset_yaml


def secilen_cihaz(istenen: str | None) -> str:
    """Egitim cihazini belirler: NVIDIA GPU > Apple Silicon (mps) > CPU."""
    if istenen:
        return istenen
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> int:
    args = build_parser().parse_args()
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("HATA: 'pip install ultralytics' calistirin")

    device = secilen_cihaz(args.device)
    batch = args.batch
    if batch == -1 and device != "0" and not str(device).isdigit():
        # AutoBatch (batch=-1) yalnizca CUDA'da calisir; Mac/CPU'da ultralytics
        # sessizce 16'ya duser ve 960 px segmentasyonda bellek yetmez.
        batch = 4
        print(f"NOT: '{device}' cihazinda AutoBatch yok; batch={batch} secildi. "
              "Bellek hatasi alirsaniz --batch 2 deneyin.")
    if device == "mps":
        print("NOT: Apple Silicon GPU (mps) kullanilacak. Egitim NVIDIA GPU'ya "
              "gore belirgin yavastir; once --epochs 10 ile deneyin.")
    elif device == "cpu":
        print("UYARI: GPU bulunamadi, CPU ile egitilecek. 150 epoch cok uzun "
              "surer; kucuk --epochs ile test edin.")
    print(f"Cihaz: {device}   batch: {batch}   imgsz: {args.imgsz}")

    work_dir = Path(args.project) / f"{args.name}_dataset"
    dataset_yaml = split_dataset(args.data_dir, work_dir, args.val_ratio, args.seed)

    model = YOLO(args.base_model)
    results = model.train(
        data=str(dataset_yaml),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=batch,
        device=device,
        seed=args.seed,
        project=args.project,
        name=args.name,
        # --- Milimetrik maske kenari icin kritik ayarlar ---
        overlap_mask=True,
        mask_ratio=1,          # maske kaybi tam cozunurlukte (varsayilan 4)
        close_mosaic=25,       # son 25 epoch mozaiksiz: gercek kadraj geometrisi
        # --- Sabit tepe kamerasina uygun konservatif augmentasyon ---
        degrees=5.0,           # kamyon platforma hafif acili girebilir
        translate=0.05,
        scale=0.20,
        shear=0.0,
        perspective=0.0,       # kamera sabit; perspektif bozma ogrenmeyi bulandirir
        flipud=0.0,            # tepe gorunumunde dikey flip gercekci degil
        fliplr=0.5,            # kamyon iki yonden de gelebilir
        mosaic=0.6,
        mixup=0.0,
        copy_paste=0.0,
        hsv_h=0.01,
        hsv_s=0.4,
        hsv_v=0.3,             # gun isigi/golge degisimi
        patience=40,
        cos_lr=True,
    )

    best = Path(results.save_dir) / "weights" / "best.pt"
    target = args.cikti
    if best.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, target)
        print(f"\nEn iyi agirliklar kopyalandi: {target}")
        print("config.yaml guncellemesi:")
        print(f"  segmentation.model_path: {target.as_posix()}")
        print(f"  segmentation.imgsz: {args.imgsz}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
