# Windows PC — Offline Pakistani CNIC OCR Lab setup

Independent **research** workspace only: `C:\Urdu-CNIC-OCR-Lab`.
**DO NOT modify `C:\FastEntrySystem`, its PostgreSQL, server/client EXEs,
production cards or installation setup.** No SecureEntry project changes.

## 1. CMD one-paste first installation

Open **Windows Command Prompt (CMD)**:

```bat
cd /d C:\ && git clone https://github.com/talhaumair5544/Urdu-CNIC-OCR-Lab.git C:\Urdu-CNIC-OCR-Lab && cd /d C:\Urdu-CNIC-OCR-Lab && powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\setup_windows_ocr.ps1 -WithUrdu
```

Requirements: Git for Windows, 64-bit Python 3.11/3.12/3.13 and an initial
internet connection. The Windows Python launcher `py` (recommended) or
`python` must be discoverable from CMD. If Python is missing, install
[official 64-bit Python 3.11](https://www.python.org/downloads/release/python-3119/)
and select **Add python.exe to PATH**, then rerun from CMD. The install does
not need Visual Studio, a running SecureEntry server or Windows admin rights
for software configuration. It does not compile SecureEntry.

This script creates `.venv\` and installs ONNXRuntime/NumPy/Pillow/PyYAML;
downloads the official **PaddlePaddle English PP-OCRv5 mobile recognizer**
`inference.onnx` and its paired `inference.yml` from Hugging Face; builds
the five-table Pakistan Geo SQLite database; and with `-WithUrdu`,
installs CPU PyTorch + torchvision + gdown + einops/OpenCV, clones official
author UTRNet code into ignored `models\upstream\UTRNet\`,
and downloads only the official **UTRNet-Small checkpoint**.
Public packages/model downloads are internet operations. Private CNIC images
are never transmitted by this setup or the OCR scripts.

Expected readiness messages:
`MODEL READY` (English ONNX), `OFFLINE SQLITE BUILT`,
then `WINDOWS OCR LAB READY`. The tests run only on synthetic/public data.

**U​TRNet model/source is licensed CC BY-NC for noncommercial research**.
Do not put this checkpoint into the released SecureEntry commercial/production
build without obtaining the author's permission. PaddleOCR model is Apache-2.0.

## If the independent OCR folder already exists

Do not clone again. To update or re-run:

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && git pull --ff-only && powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\setup_windows_ocr.ps1 -WithUrdu
```

For just English front + SQLite setup, omit `-WithUrdu` to avoid large
PyTorch/author model downloads.

## 2. Windows local GUI: crop CNIC front Name / Father Name / CNIC Number

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && .venv\Scripts\python.exe front_crop_gui.py
```

- Open front-side image stored **locally** on your own PC.
- Drag a region enclosing **ONLY** the English Name text value, click Save.
- Drag next region for Father Name, then next for CNIC 13-digit number.
- These **private image crops** are saved only to:
  `outputs\front_crops\name.png`,
  `outputs\front_crops\father.png`,
  `outputs\front_crops\cnic.png`.
- `outputs\` is git-ignored; do not share it or its screenshots publicly.
- GUI does **not** yet detect field positions automatically: operator must
  pick clear rectangles for each card design and orientation.

## 3. Offline recognition of the front (three explicit local crops)

```bat
.venv\Scripts\python.exe front_ppocrv5_english_onnx.py --name outputs\front_crops\name.png --show-text
.venv\Scripts\python.exe front_ppocrv5_english_onnx.py --father outputs\front_crops\father.png --show-text
.venv\Scripts\python.exe front_ppocrv5_english_onnx.py --cnic outputs\front_crops\cnic.png --show-text
```

- `--show-text` prints **private** OCR results only to the local terminal.
  Without it, outputs are lengths, timings and validity flags only.
- On the CNIC field, `5-7-1` or 13-digit shape validation is **syntactic
  only**; it cannot prove number is correct or belongs to anyone.
- For Name and Father Name, do not autocorrect using geodata;
  compare each spelling against the original image.
- The ONNX runner is line recognition, not an end-to-end full-card detector.

## 4. Back of CNIC: official UTRNet Small (research only)

Put a verified single-line crop inside the **ignored local** `outputs\`
directory (for example `outputs\back_line_1.png`).
Use USB to transfer images from phone; cloud uploads are not required.

```bat
.venv\Scripts\python.exe utrnet_small_infer.py --line outputs\back_line_1.png --img-width 400 --mode official --threads 4 --show-text
```

For UTRNet raw recognition **plus Geo-Mapping SQLite suggestions**:

```bat
.venv\Scripts\python.exe geo_utrnet_offline.py --line outputs\back_line_1.png --img-width 400 --mode official --threads 4 --show-text
```

The mobile evaluation found that 320px FAST misread a Chak number but the
400px OFFICIAL model and an independent EasyOCR run read a different number.
This is a *single-card experiment*, not proof official 400px always wins.
Verify each digit in the original image.

## 5. Diagnostics and privacy

```bat
.venv\Scripts\python.exe front_ppocrv5_english_onnx.py --doctor
.venv\Scripts\python.exe geo_sqlite.py stats
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_geo*.py" -v
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_front_ppocrv5_english.py" -v
```

All model files live in ignored `models\`. No OCR API is called. Python
environment under ignored `.venv\`; local Geo SQLite under
`outputs\geo\pakistan_geo.sqlite3`. Do not push a photo,
personal full CNIC, names, or unredacted OCR output to GitHub/chat.

**This does not promise 100% accuracy or yet contain an automatic full-CNIC
front+back detection GUI.** It is ready for isolated OCR benchmarks once
Windows installation reports success.
