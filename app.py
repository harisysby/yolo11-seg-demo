"""Demo web lokal: upload gambar -> deteksi + segmentasi objek dengan YOLO11-seg.

Backend FastAPI + antarmuka statis (folder static/).
Jalankan:  jalankan_demo.bat   atau   .venv\\Scripts\\python app.py   lalu buka http://127.0.0.1:7860
"""

from __future__ import annotations

import sys

try:
    import base64
    import logging
    import threading
    import webbrowser
    from contextlib import asynccontextmanager
    from pathlib import Path

    import cv2
    import numpy as np
    import uvicorn
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    from segmenter import DEFAULT_CONF, DEFAULT_MODEL, load_model, segment_image
except ModuleNotFoundError as err:
    sys.exit(
        f"Library belum terpasang di Python ini ({sys.executable}): {err.name}\n"
        "Jalankan lewat jalankan_demo.bat, atau: .venv\\Scripts\\python app.py"
    )

ROOT = Path(__file__).parent
STATIC_DIR = ROOT / "static"
SAMPLES_DIR = ROOT / "samples"
HOST, PORT = "127.0.0.1", 7860
MAX_UPLOAD_MB = 15
CONF_MIN, CONF_MAX = 0.05, 0.95
JPEG_QUALITY = 90
MODELS = {
    "yolo11n-seg.pt": {"label": "Nano", "detail": "2,9 jt parameter, paling cepat"},
    "yolo11s-seg.pt": {"label": "Small", "detail": "10,1 jt parameter, lebih akurat"},
}
SAMPLE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

log = logging.getLogger("app")
_predict_lock = threading.Lock()  # model YOLO tidak aman dipakai paralel


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Muat dan panaskan model default sekali agar permintaan pertama tetap cepat."""
    with _predict_lock:
        segment_image(np.zeros((64, 64, 3), dtype=np.uint8), model_name=DEFAULT_MODEL)
    url = f"http://{HOST}:{PORT}"
    log.info("Model siap. Buka %s", url)
    if getattr(app.state, "open_browser", False):
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    yield


app = FastAPI(title="Segmentasi Objek YOLO11", lifespan=lifespan)


@app.middleware("http")
async def revalidate_ui_files(request, call_next):
    """Browser wajib memeriksa ulang HTML/CSS/JS, agar perubahan UI langsung terlihat (ETag tetap dipakai)."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/samples", StaticFiles(directory=SAMPLES_DIR), name="samples")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/config")
def config() -> dict:
    samples = sorted(p.name for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in SAMPLE_EXTS)
    return {
        "models": [{"id": k, **v} for k, v in MODELS.items()],
        "default_model": DEFAULT_MODEL,
        "default_conf": DEFAULT_CONF,
        "conf_range": [CONF_MIN, CONF_MAX],
        "max_upload_mb": MAX_UPLOAD_MB,
        "samples": samples,
    }


def decode_upload(data: bytes) -> np.ndarray:
    """Ubah byte file menjadi array RGB, atau tolak dengan pesan yang jelas."""
    if not data:
        raise HTTPException(400, "File kosong. Pilih file gambar lain.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"Ukuran file melebihi {MAX_UPLOAD_MB} MB. Perkecil gambar lalu coba lagi.")
    bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(415, "File tidak bisa dibaca sebagai gambar. Gunakan JPG, PNG, BMP, atau WEBP.")
    return bgr[:, :, ::-1]


@app.post("/api/segment")
def segment(
    file: UploadFile = File(...),
    model: str = Form(DEFAULT_MODEL),
    conf: float = Form(DEFAULT_CONF),
    show_boxes: bool = Form(True),
) -> dict:
    if model not in MODELS:
        raise HTTPException(400, f"Model tidak dikenal: {model}.")
    if not CONF_MIN <= conf <= CONF_MAX:
        raise HTTPException(400, f"Confidence harus di antara {CONF_MIN} dan {CONF_MAX}.")
    rgb = decode_upload(file.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1))

    with _predict_lock:
        result = segment_image(rgb, model_name=model, conf=conf, show_boxes=show_boxes)

    ok, jpeg = cv2.imencode(".jpg", result.annotated_rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise HTTPException(500, "Gagal menyusun gambar hasil.")
    height, width = rgb.shape[:2]
    return {
        "image": "data:image/jpeg;base64," + base64.b64encode(jpeg.tobytes()).decode("ascii"),
        "width": width,
        "height": height,
        "model": model,
        "conf": conf,
        "num_objects": result.num_objects,
        "inference_ms": round(result.inference_ms, 1),
        "classes": [
            {"name": name, "count": count, "color": result.class_colors[name]}
            for name, count in result.counts.items()
        ],
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    log.info("Memuat model, tunggu sebentar...")
    load_model(DEFAULT_MODEL)  # unduh bobot (bila perlu) sebelum server menerima permintaan
    app.state.open_browser = True
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
