"""Web arayuzunu baslatir.

Sunucu FastAPI + uvicorn uzerinde calisir; rotalar ``src/api.py``, is
mantigi ve guvenlik sinirlari ``src/web_core.py`` icindedir.  Bu dosya
yalnizca yapilandirmayi okuyup uygulamayi ayaga kaldirir -- ``BASLAT``
betikleri bunu cagirdigi icin giris noktasi burada kalir.

    python web_server.py                 # config.yaml'daki host/port ile
    python web_server.py --port 8010     # portu gecersiz kil

API dokumantasyonu: http://<host>:<port>/docs
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Mapping, Sequence

import uvicorn

from src.api import create_app
from src.config import load_config

PROJECT_ROOT = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Damper branda tarayıcı arayüzü")
    parser.add_argument("--host", default=None, help="Dinlenecek IP adresi")
    parser.add_argument("--port", type=int, default=None, help="Dinlenecek TCP portu")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config.yaml",
        help="Proje config.yaml dosyası",
    )
    parser.add_argument(
        "--max-upload-mb",
        type=float,
        default=None,
        help="config.yaml web.max_upload_bytes değerini geçersiz kılar",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    upload_limit = None
    if args.max_upload_mb is not None:
        if args.max_upload_mb <= 0:
            raise SystemExit("--max-upload-mb pozitif olmalı")
        upload_limit = int(args.max_upload_mb * 1024 * 1024)
    config = load_config(args.config)
    web_config = config.get("web")
    if not isinstance(web_config, Mapping):
        raise SystemExit("config.yaml içinde web bölümü eksik")
    host = args.host if args.host is not None else web_config.get("host")
    port = args.port if args.port is not None else web_config.get("port")
    if not isinstance(host, str) or not host.strip():
        raise SystemExit("web.host boş olmayan bir metin olmalı")
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise SystemExit("web.port 1 ile 65535 arasında olmalı")

    app = create_app(
        config,
        project_root=config["project_root"],
        max_upload_bytes=upload_limit,
    )
    shown_host = "127.0.0.1" if host.strip() in {"0.0.0.0", "::"} else host.strip()
    print(f"Damper branda arayüzü: http://{shown_host}:{port}/")
    print(f"API dokümantasyonu:    http://{shown_host}:{port}/docs")
    print("Durdurmak için Ctrl+C")
    try:
        uvicorn.run(
            app,
            host=host.strip(),
            port=port,
            log_level="warning",
            # Cikarim uzun surebilir; baglanti erken kapanmasin.
            timeout_keep_alive=int(web_config.get("request_timeout_seconds", 120)),
        )
    except KeyboardInterrupt:
        print("\nSunucu durduruldu.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
