# Windows: Box #6-only Precision Re-Crop and Offline PaddleOCR Recheck

The previous six-box saved session and number crops have already been
successfully generated on the PC. The latest model output:

| Source | Original | Gray | Contrast |
|---|---|---|---|
| Current, Box #3 | `174` | `174` | `174` |
| Permanent, Box #6 | `Pu174` | `Pu9174` | `Pu174` |

The current digit-only field was recognized as a clean numeric string in
all 3 variants. The permanent result contains extra letter/digit symbols
and is **NOT verified**. A remaining noisy prefix may reflect an imprecise
number-only crop, adjacent Urdu text or model error. The evidence does NOT
establish the cause, nor does OCR output prove the printed number.

## One command (Windows CMD)

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && git pull --ff-only && .venv\Scripts\python.exe -m unittest discover -s tests -p "test_six_box_digit_recrop.py" -v && .venv\Scripts\python.exe six_box_digit_recrop.py --latest --threads 4 --show-digits
```

- Runs 9 SYNTHETIC offline safety tests before opening the GUI.
- Finds the latest COMPLETE local 6-box session and the most recent COMPLETE
  already-confirmed 2-crop digit check within it.
- **Only Box #6**, the permanent-address second-line image, opens.
  **Box #3** current numeric crop is reused byte-for-byte from the previous
  session; the six address boxes do NOT have to be drawn again.
- Zoom options: **Fit, 2×, 3×, 4×**. Use horizontal scrollbar to reach the
  digits in the enlarged Urdu text-line image.
- Draw a **tight green rectangle around digits only**. Avoid the neighboring
  Urdu `نمبر`, `مراد`, decorative background, clipped strokes, and the
  separate 13-digit CNIC number printed elsewhere.
- Click **Preview & Save NEW Crop**; confirm from the enlarged preview that
  the whole numeral is inside the crop and surrounding letters are excluded.
- If you cancel, nothing new is stored or inferred.
- On explicit confirmation, a **new** private digit-check subfolder is
  created, with the old current crop and newly chosen permanent crop.
  Old files are never overwritten.
- The installed English PaddleOCR v5 ONNX recognizer runs locally **once**,
  then checks both crops with Original / Grayscale / Black-White preprocessing.

The console reports per-variant inference time and its raw OCR string,
if `--show-digits` is included. Raw strings containing letters such as
`Pu174` are never silently changed or treated as clean digit-only output.

This is only an **investigation**, not auto-correction:
- Changing the permanent Chak number to match current is prohibited;
  the two addresses may legitimately differ.
- Geo-Mapping data cannot establish the printed number.
- Even three agreeing image variants are NOT independent verification.
- Any definitive saved digits require manual checking against the original
  CNIC image.

All work stays in local, Git-ignored `outputs/multi_box_crops/session_...`
with no remote OCR API, no GitHub photo upload, no personal OCR log and no
changes to the SecureEntry production server/client programs.

The author UTRNet research license restrictions remain unchanged; this
re-crop check uses the previously installed PaddleOCR ONNX model.
