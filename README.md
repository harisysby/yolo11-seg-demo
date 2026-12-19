# UAS Advanced Computer Vision: Deteksi & Segmentasi Objek dengan YOLO11-seg

Aplikasi web lokal untuk **segmentasi instance**. Upload sebuah gambar, lalu YOLO11-seg menandai setiap objek
dengan mask per piksel, kotak, dan label kelas (80 kelas COCO), serta menghitung jumlah objek per kelas.
Semua berjalan di laptop: tanpa kamera, tanpa internet (setelah setup), dan tanpa GPU NVIDIA.

Video penjelasan: https://youtu.be/EnA1gGXlvvs

![Tampilan aplikasi dalam mode Bandingkan](results/ui_demo.jpg)

## Fitur

- **Input gambar:** klik, seret file, tempel dari clipboard (Ctrl+V), atau pilih salah satu gambar contoh di `samples/`.
- **Proses otomatis:** hasil diperbarui setiap kali gambar, model, ambang confidence, atau tampilan kotak berubah.
- **Dua model:** Nano (2,9 jt parameter, cepat) dan Small (10,1 jt parameter, lebih akurat).
- **Tiga mode tampilan:** Hasil, **Bandingkan** (garis geser antara gambar asli dan hasil), dan Asli.
- **Ringkasan:** jumlah objek, waktu inferensi, jenis kelas, dan jumlah per kelas. Warna di daftar sama dengan warna mask.
- **Unduh hasil** sebagai JPG, dan tombol × untuk mengosongkan gambar.
- **Responsif dan aksesibel:** tata letak desktop, tablet, dan mobile; kontras teks lolos WCAG AA; bisa dipakai
  sepenuhnya dengan keyboard; tombol mobile minimal 44 px; menghormati pengaturan _reduced motion_.

## Isi folder

| Path                | Isi                                                              |
| ------------------- | ---------------------------------------------------------------- |
| `jalankan_demo.bat` | Cara termudah menjalankan demo (double-click)                    |
| `app.py`            | Server FastAPI: halaman web dan API `/api/segment`               |
| `static/`           | Antarmuka: `index.html`, `style.css`, `app.js`                   |
| `segmenter.py`      | Inti: memuat model (dengan cache) dan fungsi `segment_image()`   |
| `cli.py`            | Memproses satu file atau folder gambar dari terminal             |
| `benchmark.py`      | Eksperimen kecepatan (PyTorch vs OpenVINO) dan ambang confidence |
| `samples/`          | Gambar uji: `bus.jpg` dan `zidane.jpg` (aset contoh Ultralytics) |
| `models/`           | Bobot model, diunduh otomatis (tidak masuk Git)                  |
| `results/`          | Screenshot UI; keluaran `benchmark.py` dan `cli.py` ditulis ke sini |
| `tests/`            | 20 unit test pytest untuk API, model, dan CLI                    |
| `LICENSE`           | Lisensi AGPL-3.0                                                 |

## Setup (sekali saja)

Butuh Windows, Python 3.12, dan [uv](https://docs.astral.sh/uv/). Python 3.14 bawaan sistem belum didukung
semua library, jadi proyek ini memakai lingkungan `.venv` sendiri.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
```

Bobot `yolo11n-seg.pt` dan `yolo11s-seg.pt` diunduh otomatis ke `models/` saat pertama dijalankan.

## Menjalankan

**Double-click `jalankan_demo.bat`**, lalu tunggu 20–40 detik. Model dimuat dulu, kemudian browser terbuka sendiri
di http://127.0.0.1:7860. Biarkan jendela hitamnya tetap terbuka selama aplikasi dipakai; tutup jendela itu untuk
menghentikan aplikasi.

Perintah lain (dari folder proyek):

```powershell
.venv\Scripts\python app.py            # sama dengan jalankan_demo.bat
.venv\Scripts\python cli.py samples    # proses satu folder gambar -> results\output\
.venv\Scripts\python benchmark.py      # eksperimen, 2-3 menit; ekspor OpenVINO otomatis saat pertama kali
.venv\Scripts\python -m pytest         # jalankan tes
```

## Cara kerja singkat

```
Browser (static/app.js)                    Server (app.py)                  Model (segmenter.py)
upload / contoh / tempel  ── POST /api/segment ──>  validasi file & parameter  ──>  YOLO11-seg (CPU)
                                             <──  JSON: gambar hasil (base64),      mask, kotak, kelas,
tampilkan hasil + ringkasan                       jumlah per kelas + warna,         warna per kelas
                                                  waktu inferensi
```

- Gambar diubah ke 640×640 (letterbox), lalu model memprediksi kotak, kelas, dan 32 koefisien mask per objek.
  Mask = sigmoid(kombinasi 32 prototype × koefisien), dipotong sesuai kotak. NMS memakai IoU 0,7.
- Model dimuat sekali dan dipanaskan saat server mulai, sehingga permintaan pertama tidak lambat.
- Permintaan ke model dijalankan satu per satu (dengan _lock_). Permintaan lama dibatalkan dari browser bila
  pengaturan diubah lagi.

### API

| Endpoint            | Keterangan                                                                                 |
| ------------------- | ------------------------------------------------------------------------------------------ |
| `GET /`             | Halaman aplikasi                                                                           |
| `GET /api/config`   | Daftar model, confidence default dan rentangnya, batas ukuran upload, daftar gambar contoh |
| `POST /api/segment` | Form multipart: `file` (wajib), `model`, `conf` (0,05–0,95), `show_boxes`                  |

Respons `POST /api/segment`: `image` (data URL JPEG), `width`, `height`, `model`, `conf`, `num_objects`,
`inference_ms`, dan `classes` (daftar `{name, count, color}`). Kesalahan dibalas dengan pesan berbahasa Indonesia:
400 (model/confidence tidak valid, file kosong), 413 (lebih dari 15 MB), 415 (bukan gambar).

## Hasil eksperimen (Intel Core Ultra 7 258V, GPU Arc 140V)

| Model       | PyTorch CPU | OpenVINO CPU | OpenVINO GPU Arc |
| ----------- | ----------- | ------------ | ---------------- |
| yolo11n-seg | 138 ms      | 100 ms       | 29 ms            |
| yolo11s-seg | 276 ms      | 201 ms       | 30 ms            |

Median waktu per gambar (5 kali ulang × 6 gambar), termasuk pra- dan pascaproses. Data lengkap dihasilkan
`benchmark.py` ke `results/benchmark_speed.csv` dan `results/conf_sweep.csv` (tidak disertakan di repo). Aplikasi web memakai PyTorch CPU.

## Tes

```powershell
.venv\Scripts\python -m pytest --cov=app --cov=segmenter --cov=cli
```

20 tes, coverage 91%. Tes mencakup endpoint API (termasuk penolakan file kosong, terlalu besar, bukan gambar,
model tidak dikenal, dan confidence di luar rentang), fungsi segmentasi, dan CLI.

## Masalah yang sering muncul

| Gejala                                                 | Penyebab dan solusi                                                                               |
| ------------------------------------------------------ | ------------------------------------------------------------------------------------------------- |
| `No module named 'gradio'`, `fastapi`, atau sejenisnya | Dijalankan dengan Python sistem. Pakai `jalankan_demo.bat` atau `.venv\Scripts\python app.py`.    |
| Browser menampilkan "Server tidak merespons"           | Jendela `jalankan_demo.bat` sudah ditutup. Jalankan lagi lalu muat ulang halaman.                 |
| Tampilan masih versi lama                              | Tekan Ctrl+Shift+R sekali.                                                                        |
| Port 7860 sudah dipakai                                | Aplikasi sudah berjalan di jendela lain. Tutup jendela itu, atau buka saja http://127.0.0.1:7860. |
| Permintaan pertama lama                                | Normal saat model Small dipakai pertama kali, karena model dimuat saat itu.                       |

## Keterbatasan

- Hanya 80 kelas COCO; objek di luar daftar tidak dikenali tanpa fine-tuning.
- Tidak ada training ulang; akurasi (mAP) mengacu ke angka resmi Ultralytics, bukan evaluasi sendiri.
- Objek sangat kecil atau tertutup sering terlewat, dan tepi mask kasar karena prototype berukuran 160×160.

## Sumber

- Model: [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- Gambar contoh di repo: `bus.jpg` dan `zidane.jpg` dari aset contoh Ultralytics.
- Model dilatih pada COCO (anotasi berlisensi CC BY 4.0; foto Flickr dengan lisensi masing-masing).

## Lisensi

AGPL-3.0, mengikuti Ultralytics. Lihat `LICENSE`.
