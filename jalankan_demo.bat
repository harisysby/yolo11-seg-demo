@echo off
rem Jalankan demo segmentasi YOLO11 dengan Python dari .venv (bukan Python sistem).
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Folder .venv tidak ditemukan. Lakukan setup dulu, lihat README.md.
    pause
    exit /b 1
)
echo Memuat model, tunggu sekitar 20-40 detik. Browser akan terbuka otomatis...
".venv\Scripts\python.exe" app.py
if errorlevel 1 (
    echo.
    echo [ERROR] Aplikasi berhenti dengan error. Salin pesan di atas lalu kirimkan.
    pause
)
