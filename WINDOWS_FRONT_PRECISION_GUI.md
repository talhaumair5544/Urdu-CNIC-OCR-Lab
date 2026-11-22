# Windows FRONT CNIC — value-only precision crop and offline OCR

The Windows front diagnostic has already proved the root geometry issue:
- NAME crop: 238×96px; original CTC visible content only 119px.
- FATHER NAME crop: 383×85px; original CTC content only 217px.
- CNIC NUMBER crop: 297×92px; original CTC content only 155px.
- The previous `max-width=960` vs `1280` runs were the SAME effective
  input geometry on all three saved crops.
- Horizontal stretching sometimes made name/father glyphs more legible,
  but **CNIC format failed in all 9 diagnostic variants**. Some readings
  included `Identity Number` letters, suggesting the *printed label* or
  neighboring text may be present in the old CNIC crop. That is a clue,
  not proof of the exact failure mechanism.

The next research step is to reselect the original image's
**actual field VALUES** with larger screen zoom and explicit preview.
This step is separate from production; do not silently alter a printed
name or invent missing numbers. No model changes or new downloads.

## One Windows CMD command

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && git pull --ff-only && .venv\Scripts\python.exe -m unittest discover -s tests -p "test_front_precision_crop_gui.py" -v && .venv\Scripts\python.exe front_precision_crop_gui.py --show-text
```

The GUI opens a local image picker. Select the ORIGINAL CNIC **FRONT**
image from your own PC. No file is uploaded or its path committed.

## Exactly THREE precise regions, manually previewed

1. **Box 1 — NAME VALUE ONLY**. Exclude the printed "Name" label.
2. **Box 2 — FATHER NAME VALUE ONLY**. Exclude the printed "Father Name"
   label and neighboring image/patterns.
3. **Box 3 — 13-DIGIT ID VALUE ONLY**. Exclude the complete printed
   "Identity Number" label, the person's name, QR/photo and other text.
   Include all 13 printed digits and actual separators; leave a small
   margin to avoid cutting the leftmost/rightmost digits.

The GUI has Fit / 2x / 3x / 4x zoom, horizontal/vertical scrollbars,
Clear Box, Preview & Save Box, Undo Last, and Finish & Run Offline OCR.
Each confirmed region appears as a RED rectangle labeled 1, 2 or 3.
Every crop is displayed enlarged and requires an explicit YES.
Old `outputs/front_crops/name.png`, `father.png` and `cnic.png` are
**never overwritten**.

New private ignored session:

```text
outputs\front_precision\session_YYYYMMDD_HHMMSS_XXXXXXXX\
    01_name.png
    02_father.png
    03_cnic.png
    boxes.json
    overview_numbered.png
```

`overview_numbered.png` contains the full unredacted CNIC front image
with numbered rectangles. It is sensitive: NEVER upload this image or
its crops to a public GitHub repository. Mask all numbers, portrait and
other identifying details if sharing a screenshot.

When all 3 are saved, click **Finish & Run Offline OCR**. The program
loads the ALREADY installed English PP-OCRv5 ONNX model ONCE and runs
1x original / 2x horizontal *diagnostic* tests on each local crop.

The console prints raw NAME/FATHER OCR only when explicitly run with
`--show-text`. The CNIC digits are **masked with X** even when this
flag is present; only syntactic 5-7-1/13-digit pass flags are printed
for the ID. It also flags possible `Identity Number` label contamination
and non-digit characters. All outputs are UNVERIFIED: **do not** read
a syntax pass as a genuine validated CNIC number.

If the name/father lettering and/or CNIC digits still misread after a
clean original-image crop, the next step is to try a separate offline
recognition engine (not another round of arbitrary aspect distortion),
while keeping original-image human verification as the final gate.

## Data protection

Only local, Git-ignored crop images and their rectangle coordinates
are saved. OCR strings are not stored. No remote API, CNIC upload,
automatic database fill, production SecureEntry changes or compilation.
