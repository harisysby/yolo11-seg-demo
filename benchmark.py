"""Eksperimen untuk bagian analisis di slide.

1. Kecepatan: YOLO11n-seg vs YOLO11s-seg, backend PyTorch CPU vs OpenVINO (CPU & GPU Intel Arc).
2. Pengaruh ambang confidence terhadap jumlah objek terdeteksi.

Hasil: results/benchmark_speed.csv, results/benchmark_speed.png,
       results/conf_sweep.csv, results/conf_sweep.png
Jalankan:  .venv\\Scripts\\python benchmark.py
"""

from __future__ import annotations

import logging
import statistics
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from segmenter import IMG_SIZE, MODELS_DIR  # noqa: E402

ROOT = Path(__file__).parent
SAMPLES_DIR = ROOT / "samples"
RESULTS_DIR = ROOT / "results"
MODELS = ["yolo11n-seg", "yolo11s-seg"]
WARMUP_RUNS = 3
TIMED_RUNS = 5
CONF_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
log = logging.getLogger("benchmark")


def load_samples() -> list:
    images = [cv2.imread(str(p)) for p in sorted(SAMPLES_DIR.glob("*.jpg"))]
    images = [img for img in images if img is not None]
    if not images:
        raise FileNotFoundError(f"Tidak ada gambar .jpg di {SAMPLES_DIR}")
    return images


def openvino_dir(name: str) -> Path:
    """Ekspor model ke format OpenVINO (FP32) sekali saja."""
    target = MODELS_DIR / f"{name}_openvino_model"
    if not target.exists():
        YOLO(str(MODELS_DIR / f"{name}.pt")).export(format="openvino", imgsz=IMG_SIZE)
    return target


def time_model(model: YOLO, images: list, device: str) -> float:
    """Rata-rata waktu inferensi per gambar (ms), setelah pemanasan."""
    for _ in range(WARMUP_RUNS):
        model.predict(images[0], imgsz=IMG_SIZE, device=device, verbose=False)
    samples_ms = []
    for img in images:
        for _ in range(TIMED_RUNS):
            start = time.perf_counter()
            model.predict(img, imgsz=IMG_SIZE, device=device, verbose=False)
            samples_ms.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples_ms)


def speed_benchmark(images: list) -> pd.DataFrame:
    rows = []
    for name in MODELS:
        configs = [
            ("PyTorch (CPU)", str(MODELS_DIR / f"{name}.pt"), "cpu"),
            ("OpenVINO (CPU)", str(openvino_dir(name)), "intel:cpu"),
            ("OpenVINO (GPU Arc)", str(openvino_dir(name)), "xpu"),
        ]
        for backend, path, device in configs:
            try:
                ms = time_model(YOLO(path, task="segment"), images, device)
            except Exception as err:  # backend opsional, mis. driver GPU tidak tersedia
                log.warning("Lewati %s %s: %s", name, backend, err)
                continue
            rows.append({"model": name, "backend": backend, "ms_per_image": round(ms, 1),
                         "fps": round(1000 / ms, 1)})
            log.info("%-12s %-20s %7.1f ms  (%.1f FPS)", name, backend, ms, 1000 / ms)
    return pd.DataFrame(rows)


def conf_sweep(images: list) -> pd.DataFrame:
    model = YOLO(str(MODELS_DIR / "yolo11n-seg.pt"))
    rows = []
    for conf in CONF_LEVELS:
        total = sum(
            len(model.predict(img, conf=conf, imgsz=IMG_SIZE, device="cpu", verbose=False)[0].boxes)
            for img in images
        )
        rows.append({"confidence": conf, "total_objects": total})
    return pd.DataFrame(rows)


def plot_speed(df: pd.DataFrame, out: Path) -> None:
    pivot = df.pivot(index="model", columns="backend", values="ms_per_image")
    ax = pivot.plot(kind="bar", figsize=(8, 4.5), rot=0, width=0.75)
    ax.set_ylabel("Waktu per gambar (ms, median)")
    ax.set_xlabel("")
    ax.set_title("Kecepatan inferensi YOLO11-seg di Intel Core Ultra 7 258V")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(out, dpi=160)
    plt.close()


def plot_conf(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df["confidence"], df["total_objects"], marker="o")
    ax.set_xlabel("Ambang confidence")
    ax.set_ylabel("Total objek terdeteksi (6 gambar)")
    ax.set_title("Pengaruh ambang confidence (YOLO11n-seg)")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(out, dpi=160)
    plt.close(fig)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    RESULTS_DIR.mkdir(exist_ok=True)
    images = load_samples()

    speed = speed_benchmark(images)
    speed.to_csv(RESULTS_DIR / "benchmark_speed.csv", index=False)
    plot_speed(speed, RESULTS_DIR / "benchmark_speed.png")

    sweep = conf_sweep(images)
    sweep.to_csv(RESULTS_DIR / "conf_sweep.csv", index=False)
    plot_conf(sweep, RESULTS_DIR / "conf_sweep.png")
    log.info("\n%s\n\n%s", speed.to_string(index=False), sweep.to_string(index=False))


if __name__ == "__main__":
    main()
