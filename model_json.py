"""Egitilmis modelin bilgilerini JSON olarak disa aktarir (model karti).

Kullanim:
    python model_json.py
    python model_json.py --model weights/dumper_seg_cam6_v7.pt --cikti v7.json
    python model_json.py --gecmis          # epoch epoch egitim gecmisini de yaz

.pt dosyasinin icindeki metadata'yi (sinif listesi, girdi boyutu, dogrulama
skorlari, egitim hiperparametreleri) okunabilir tek bir JSON'a yazar.
Agirliklar JSON'a girmez -- bu dosya modeli *tanimlar*, calistirmaz.
Modeli baska bir ortamda calistirmak icin ONNX export gerekir (bkz. README).

Not: egitim yapilan makineye ozel dosya yollari (kullanici adi vb.) bilerek
temizlenir, JSON'a yalnizca dosya adlari yazilir.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Sequence

# Egitim ayarlarindan JSON'a yazilmayan alanlar: makineye ozel yollar ya da
# modeli tanimlamayan calisma zamani bayraklari.
_YOL_ALANLARI = ("model", "data", "resume", "save_dir", "project", "source", "cfg", "tracker")

_HIPERPARAMETRE_ALANLARI = (
    "epochs", "patience", "batch", "imgsz", "optimizer", "seed", "deterministic",
    "cos_lr", "close_mosaic", "amp", "fraction", "freeze", "overlap_mask",
    "mask_ratio", "dropout", "single_cls", "rect", "multi_scale",
    "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs", "warmup_momentum",
    "warmup_bias_lr", "box", "cls", "dfl", "nbs",
    "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear",
    "perspective", "flipud", "fliplr", "bgr", "mosaic", "mixup", "cutmix",
    "copy_paste", "copy_paste_mode", "auto_augment", "erasing",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _sadelestir(value: Any) -> Any:
    """JSON'a yazilamayan tipleri stringe cevirir."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _sadelestir(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sadelestir(v) for v in value]
    return str(value)


def _egitim_ayarlari(train_args: dict[str, Any]) -> dict[str, Any]:
    """Hiperparametreleri secer, makineye ozel yollari dosya adina indirger."""
    ayarlar = {
        alan: _sadelestir(train_args[alan])
        for alan in _HIPERPARAMETRE_ALANLARI
        if alan in train_args
    }
    kaynaklar: dict[str, Any] = {}
    for alan in _YOL_ALANLARI:
        deger = train_args.get(alan)
        if isinstance(deger, str) and deger:
            # Windows ve POSIX ayraclarinin ikisini de kes -- egitim Windows'ta yapildi.
            kaynaklar[alan] = deger.replace("\\", "/").rsplit("/", 1)[-1]
    if kaynaklar:
        ayarlar["kaynaklar"] = kaynaklar
    return ayarlar


def model_karti(model_path: Path, gecmis: bool = False) -> dict[str, Any]:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - ortam hatasi
        raise SystemExit(
            "torch bulunamadi. Once ortami kurun (BASLAT_WINDOWS.cmd / BASLAT_MAC.command)\n"
            "ya da: .venv/bin/python model_json.py"
        ) from exc

    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    model = ckpt.get("model")
    train_args = ckpt.get("train_args") or {}
    if not isinstance(train_args, dict):
        train_args = {}

    names = getattr(model, "yaml", None)
    sinif_sayisi = names.get("nc") if isinstance(names, dict) else None
    siniflar = getattr(model, "names", None)

    kart: dict[str, Any] = {
        "dosya": {
            "ad": model_path.name,
            "boyut_bayt": model_path.stat().st_size,
            "sha256": _sha256(model_path),
        },
        "model": {
            "mimari": "YOLOv8n-seg",
            "gorev": train_args.get("task") or "segment",
            "cerceve": "ultralytics",
            "ultralytics_surumu": ckpt.get("version"),
            "lisans": ckpt.get("license"),
            "egitim_tarihi": ckpt.get("date"),
            "sinif_sayisi": sinif_sayisi,
            "siniflar": _sadelestir(siniflar),
            "girdi_boyutu_px": train_args.get("imgsz"),
            "girdi_bicimi": "RGB, kare (letterbox), 0-1 normalize",
            "cikti_bicimi": "maske poligonu + bbox + guven skoru (sinif basina)",
        },
        "dogrulama_skorlari": _sadelestir(ckpt.get("train_metrics")),
        "egitim_ayarlari": _egitim_ayarlari(train_args),
    }

    results = ckpt.get("train_results")
    if gecmis and isinstance(results, dict):
        kart["egitim_gecmisi"] = _sadelestir(results)
    elif isinstance(results, dict) and "epoch" in results:
        kart["egitim_ayarlari"]["tamamlanan_epoch"] = len(results["epoch"])

    return kart


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Egitilmis modelin bilgilerini JSON model karti olarak yazar."
    )
    kok = Path(__file__).resolve().parent
    parser.add_argument("--model", type=Path,
                        default=kok / "weights" / "dumper_seg_cam6_v6.pt",
                        help="Okunacak .pt dosyasi (varsayilan: paketteki v6 modeli).")
    parser.add_argument("--cikti", type=Path, default=None,
                        help="Yazilacak JSON (varsayilan: modelin yanina .json olarak).")
    parser.add_argument("--gecmis", action="store_true",
                        help="Epoch epoch egitim gecmisini de ekler (dosya buyur).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.model.is_file():
        print(f"Model bulunamadi: {args.model}", file=sys.stderr)
        return 1

    cikti = args.cikti or args.model.with_suffix(".json")
    kart = model_karti(args.model, gecmis=args.gecmis)
    cikti.parent.mkdir(parents=True, exist_ok=True)
    cikti.write_text(json.dumps(kart, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Yazildi: {cikti}")
    skorlar = kart.get("dogrulama_skorlari") or {}
    if "metrics/mAP50(M)" in skorlar:
        print(f"  maske mAP50 = {skorlar['metrics/mAP50(M)']:.4f}, "
              f"mAP50-95 = {skorlar['metrics/mAP50-95(M)']:.4f}")
    print(f"  siniflar: {kart['model']['siniflar']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
