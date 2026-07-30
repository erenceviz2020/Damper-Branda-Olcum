"""Tek görsel veya klasör için branda (örtme) çıkarımı — fail-closed pipeline.

Kullanim:
    .venv-train\\Scripts\\python infer.py "C:\\...\\Cam6 - Yeni"
    python infer.py tek_gorsel.jpg
    python infer.py klasor --no-recursive

Segmentasyon + sert geometri dogrulamasi + perspektifli branda render eder.
Kabul edilen kareler icin outputs/ altina _before/_after/_detection yazilir;
tam gorunur olmayan (kirpik) kareler reddedilir (failed/). Ozet: reports/summary.json
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from src.config import load_config
from src.pipeline import TarpPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Damper yuzeyini segmentleyip dogrulanmis brandayla ortup ciktilar uretir."
    )
    parser.add_argument("input", type=Path,
                        help="Tek gorsel veya batch islenecek klasor.")
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().with_name("config.yaml"),
                        help="YAML config (varsayilan: proje config.yaml).")
    recursion = parser.add_mutually_exclusive_group()
    recursion.add_argument("--recursive", dest="recursive", action="store_true",
                           help="Alt klasorleri de tara.")
    recursion.add_argument("--no-recursive", dest="recursive", action="store_false",
                           help="Yalnizca verilen klasoru tara.")
    parser.set_defaults(recursive=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    project_root = Path(config["project_root"])
    pipeline = TarpPipeline(config, project_root=project_root)
    results = pipeline.run(args.input, recursive=args.recursive)

    accepted = sum(item.status == "accepted" for item in results)
    rejected = sum(item.status == "rejected" for item in results)
    errors = sum(item.status == "error" for item in results)
    summary_path = pipeline.reports_dir / "summary.json"
    print(f"Tamamlandi: toplam={len(results)}, kabul={accepted}, "
          f"ret={rejected}, hata={errors}")
    print(f"Ozet rapor: {summary_path}")

    fail_on_rejected = config["inference"]["fail_on_rejected"]
    if not isinstance(fail_on_rejected, bool):
        raise ValueError("inference.fail_on_rejected must be boolean")
    if errors or (fail_on_rejected and rejected):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
