"""Inti deteksi + segmentasi instance memakai YOLO11-seg (Ultralytics)."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from ultralytics import YOLO
from ultralytics.utils.plotting import colors

MODELS_DIR = Path(__file__).parent / "models"
DEFAULT_MODEL = "yolo11n-seg.pt"
DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.7
IMG_SIZE = 640


@dataclass(frozen=True)
class SegResult:
    """Hasil satu gambar: gambar beranotasi (RGB), jumlah per kelas, waktu inferensi."""

    annotated_rgb: np.ndarray
    counts: dict[str, int]
    inference_ms: float
    num_objects: int
    class_colors: dict[str, str]  # nama kelas -> warna mask (hex), sama dengan di gambar


@lru_cache(maxsize=4)
def load_model(name: str = DEFAULT_MODEL) -> YOLO:
    """Muat model dari folder models/ sekali lalu simpan di cache.

    Bobot .pt diunduh otomatis ke models/ bila belum ada. Nama yang berakhiran
    `_openvino_model` menunjuk ke model hasil ekspor OpenVINO (lihat benchmark.py).
    """
    MODELS_DIR.mkdir(exist_ok=True)
    return YOLO(str(MODELS_DIR / name), task="segment")


def segment_image(
    image_rgb: np.ndarray,
    model_name: str = DEFAULT_MODEL,
    conf: float = DEFAULT_CONF,
    iou: float = DEFAULT_IOU,
    show_boxes: bool = True,
) -> SegResult:
    """Jalankan segmentasi pada gambar RGB (H, W, 3) dan kembalikan hasilnya."""
    if image_rgb is None or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Gambar harus berupa array RGB berbentuk (tinggi, lebar, 3).")
    if not 0.0 < conf < 1.0:
        raise ValueError("Confidence harus di antara 0 dan 1.")

    model = load_model(model_name)
    image_bgr = image_rgb[:, :, ::-1]
    start = time.perf_counter()
    result = model.predict(
        image_bgr, conf=conf, iou=iou, imgsz=IMG_SIZE, device="cpu", verbose=False
    )[0]
    elapsed_ms = (time.perf_counter() - start) * 1000

    class_ids = result.boxes.cls.int().tolist() if result.boxes is not None else []
    counts = dict(Counter(result.names[i] for i in class_ids).most_common())
    class_colors = {result.names[i]: "#{:02X}{:02X}{:02X}".format(*colors(i, False)) for i in set(class_ids)}
    annotated_bgr = result.plot(boxes=show_boxes, masks=True)
    return SegResult(
        annotated_rgb=annotated_bgr[:, :, ::-1].copy(),
        counts=counts,
        inference_ms=elapsed_ms,
        num_objects=len(class_ids),
        class_colors=class_colors,
    )


def format_counts(counts: dict[str, int]) -> str:
    """Ringkasan teks jumlah objek per kelas untuk ditampilkan di UI/CLI."""
    if not counts:
        return "Tidak ada objek terdeteksi."
    return "\n".join(f"{name}: {total}" for name, total in counts.items())
