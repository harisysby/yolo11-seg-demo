"""Proses satu gambar atau satu folder gambar dari terminal.

Contoh:
    .venv\\Scripts\\python cli.py samples
    .venv\\Scripts\\python cli.py samples\\bus.jpg --conf 0.4 --model yolo11s-seg.pt
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2

from segmenter import DEFAULT_CONF, DEFAULT_MODEL, format_counts, segment_image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
log = logging.getLogger("cli")


def collect_images(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(p for p in target.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    raise FileNotFoundError(f"Tidak ditemukan: {target}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Segmentasi objek YOLO11-seg")
    parser.add_argument("input", type=Path, help="file gambar atau folder")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF)
    parser.add_argument("--out", type=Path, default=Path("results/output"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    images = collect_images(args.input)
    if not images:
        log.error("Tidak ada gambar di %s", args.input)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)

    for path in images:
        bgr = cv2.imread(str(path))
        if bgr is None:
            log.warning("Lewati (gagal dibaca): %s", path)
            continue
        result = segment_image(bgr[:, :, ::-1], model_name=args.model, conf=args.conf)
        out_path = args.out / f"{path.stem}_seg.jpg"
        cv2.imwrite(str(out_path), result.annotated_rgb[:, :, ::-1])
        log.info(
            "\n== %s  (%d objek, %.0f ms) -> %s\n%s",
            path.name, result.num_objects, result.inference_ms, out_path,
            format_counts(result.counts),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
