# Windows CNIC FRONT: independent EasyOCR English second-opinion (CPU)

The prior PP-OCRv5 English FRONT results remained inaccurate despite
careful crop selection:

- Name: short output with uncertain first letters even in new precise crop.
- Father Name: missing/misrecognized characters.
- 13-digit identity number: **zero of two** new precision-crop passes
  achieved a syntactically valid 5-7-1 / 13-digit OCR format.
- PaddleOCR is extremely fast (~9–13 ms measured per field), but this is
  not enough without accurate recognition.

Rather than inventing digits or repeating more contrast filters, this
phase uses an **independently trained EasyOCR English** recognition-only
model (Apache 2.0), keeping the existing PaddleOCR pipeline unchanged.

EasyOCR official documentation:
- https://www.jaided.ai/easyocr/documentation/
- https://github.com/JaidedAI/EasyOCR
- https://pypi.org/project/easyocr/

The independent EasyOCR model is a **second opinion**, not confirmation
of an actual person's identity, name or CNIC number.

## 1. First-time setup (requires internet ONLY to obtain software / PUBLIC model)

From standard Windows CMD (not within Termux):

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && git pull --ff-only && .venv\Scripts\python.exe -m unittest discover -s tests -p "test_easyocr_front_second_opinion.py" -v && .venv\Scripts\python.exe -m venv .venv-easyocr && .venv-easyocr\Scripts\python.exe -m pip install --disable-pip-version-check torch torchvision --index-url https://download.pytorch.org/whl/cpu && .venv-easyocr\Scripts\python.exe -m pip install --disable-pip-version-check easyocr==1.7.2 && .venv-easyocr\Scripts\python.exe easyocr_front_second_opinion.py --prepare-model --threads 4
```

**Important:** PyTorch and EasyOCR can have sizeable downloads and disk
usage. This creates a SECOND virtual environment `.venv-easyocr` under
the independent lab; `.venv` running existing UTRNet/PaddleOCR is NOT
altered. If internet is slow or pip fails, do not delete the existing
`.venv`; resolve setup separately. This is only research; no EXE build.

`--prepare-model` explicitly permits EasyOCR to download only its
official English recognition model into ignored `models/easyocr`.
No personal image is read during installation or model preparation.

A successful setup prints `PUBLIC WEIGHTS READY`. You only need to
run the setup once. The new script can be safely syntax-tested in the
existing `.venv` even without EasyOCR installed, because EasyOCR
dependencies are imported only inside its separate runtime modes.

## 2. Actual second-engine OCR test — COMPLETELY OFFLINE

Once setup has completed successfully, run:

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && .venv-easyocr\Scripts\python.exe easyocr_front_second_opinion.py --latest --threads 4 --show-text
```

Reads the latest complete saved 3-box VALUE-ONLY front session:

```text
outputs\front_precision\session_*\
  01_name.png
  02_father.png
  03_cnic.png
  boxes.json
```

No new CNIC image selection, redraw, EXE, upload or production import.
The script independently verifies the roles and files before reading.
All OCR runs use `easyocr.Reader(['en'], gpu=False, detector=False,
download_enabled=False)`: recognition-only; no model downloading or
remote API. The OCR model is initialized once.

- NAME: unrestricted English recognition.
- FATHER NAME: unrestricted English recognition.
- CNIC Number: unrestricted recognition + an extra constrained read with
  `allowlist="0123456789-"`. The allowlist can force incorrectly recognized
  non-digit glyphs into numeric characters! A syntactically valid result
  is **not** verification and MUST NOT be auto-saved.
- Compares independent output with prior PaddleOCR readings **manually**.
  Text is NOT used to fill or correct any private/person record.
- Reports recognition time, output character counts, model score (a model
  score is NOT proof), CNIC format-only passes and agreement flags.

Privacy:
- `--show-text` reveals Name and Father OCR text ONLY on local CMD.
- CNIC DIGITS are masked with `X` even when `--show-text` is present.
- No OCR text or crop is saved, logged to file, sent to Github, web,
  model provider, or SecureEntry; all image files are in gitignored
  `outputs/`.
- No automatic correction of names, 13-digit numbers, or address data.

If packages are missing, run the setup command above. You can check the
separate environment without opening a CNIC photo:

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && .venv-easyocr\Scripts\python.exe easyocr_front_second_opinion.py --doctor
```

## 3. What we need after the local test

Share redacted CMD output for recognition quality and speeds. If both
independent models still miss names or individual digits, the next
priority is image-resolution/crop-quality audit and a manual verification
gate rather than guessing digits or declaring the system production-ready.

The production SecureEntry repository `C:\FastEntrySystem` remains
untouched; UTRNet's separate research/noncommercial conditions remain
unchanged. EasyOCR itself is Apache-2.0 licensed, while redistributed
third-party weights and dependencies may have additional terms to
verify before commercial deployment.
