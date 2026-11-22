# Windows SIX-BOX saved-address OCR + offline Geo SQLite (Phase next)

The Windows GUI `multi_box_crop_gui.py` provides **3 CURRENT and 3
PERMANENT** manually selected private back-side CNIC crop boxes. The user
has confirmed on their own PC that the six red boxes are aligned correctly.

## Numbered meanings — no guessing

| Saved numbered box | Actual use |
|---|---|
| #1 `01_current_1.png` | Current-address Urdu heading — NOT an address OCR line |
| #2 `02_current_2.png` | Current-address first text line |
| #3 `03_current_3.png` | Current-address second text line including Chak digits |
| #4 `04_permanent_1.png` | Permanent-address Urdu heading — NOT an address OCR line |
| #5 `05_permanent_2.png` | Permanent-address first text line |
| #6 `06_permanent_3.png` | Permanent-address second text line including Chak digits |

We read **only #2, #3, #5 and #6** with official UTRNet-Small at 400
image width (one model load); **#1 and #4 are heading crops**.
The two address types remain separate. District/tehsil/post office/Chak
suffix suggestions are looked up in the user's **offline unverified**
Geo SQLite database. Digits are NEVER auto-corrected or copied from one
address to the other, even if the two addresses appear identical in a
single screenshot. Any mismatch needs original-image verification.

## One command on the Windows CMD

Use the existing populated local folder (no new manual crop needed):

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && git pull --ff-only && .venv\Scripts\python.exe -m unittest discover -s tests -p "test_six_box_geo_ocr.py" -v && .venv\Scripts\python.exe six_box_geo_ocr.py --latest --img-width 400 --mode official --threads 4 --show-text
```

- `--latest`: choose newest **complete** six-box saved session from the
  ignored `outputs\multi_box_crops\session_...` directory. Skip incomplete
  sessions; never mix boxes from different images/sessions.
- To choose an explicit older private session, use `--session "LOCAL_PATH"`
  instead of `--latest`.
- Reads the six-box `boxes.json` metadata and ensures each role and file
  matches the user-saved order. The metadata has box coordinates and
  filenames only, not OCR text.
- Performs FOUR separate local UTRNet recognitions and offline SQLite
  fuzzy place-name suggestions. Prints time taken per crop and separately
  compares observed current/permanent Chak numbers without assuming the
  two addresses must match.
- `--show-text` reveals private OCR content **only on your PC's terminal**.
  Omit it to show timing, candidate counts and warnings only. Redact any
  personal information before sharing screenshots.
- Does not upload, save, auto-approve, re-label, auto-correct or write
  private OCR strings to disk. This is command-line research, not a
  production SecureEntry form update.

## If the OCR misses a Chak digit

The saved first/second-line crop can contain a wide Urdu line and numerals.
The model may still read 174, 104 or 114 for the same printed number.
**Geographic names are NOT numeric evidence.** Inspect the original image;
then, if needed, use the independently installed PP-OCRv5 English digit-only
GUI `back_digit_crop_gui.py` and `back_digit_compare_onnx.py`.

UTRNet is licensed for noncommercial research. Do not deploy its author
weights commercially without the required rights. The production
`C:\FastEntrySystem` and Server/Client EXEs are untouched.
