# Windows Offline — Back-side Chak Number Precision Check

Purpose: after UTRNet-Small official 400px misread the **permanent** Chak
number on one Windows sample while reading the current line correctly,
run a separate fast PP-OCRv5 English model on manually selected numeric
glyphs (not full Urdu text). This is **research only**. No changes to
SecureEntry, no card auto-fill, no numeric corrections without human review.

The existing Windows installation already contains the official English
ONNX model, Pillow and tkinter. **No extra model or package required**.

## Step 1: Update code and run synthetic tests

Windows CMD:

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && git pull --ff-only && .venv\Scripts\python.exe -m unittest discover -s tests -p "test_back_digit_compare_onnx.py" -v
```

Seven synthetic checks cover redacted output, numeric validation,
mismatch-vs-agreement and approved-save prohibition. Tests do not use private
identifiers, images or names.

## Step 2: Visually crop the two printed Chak numbers

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && .venv\Scripts\python.exe back_digit_crop_gui.py --image "C:\PATH\TO\ORIGINAL\CNIC_BACK.jpeg"
```

In the GUI, drag a tight rectangle around the **CURRENT address Chak number
digits ONLY**. Exclude `نمبر`, `مراد`, other Urdu text, the QR code and the
13-digit ID printed elsewhere on the card. Click **Preview, Confirm & Next**.
Inspect the enlarged 1-to-6-digit crop and confirm if complete.

Repeat for **PERMANENT address Chak number**, using the original photo,
**not** a screenshot or current-address crop. It is normal for the two
addresses to be different; do not assume the numbers must match.

After confirmation, the GUI saves:
`outputs\back_digit_crops\current.png`
and `outputs\back_digit_crops\permanent.png`. Both are PRIVATE LOCAL files,
excluded from Git by `.gitignore`. Never upload them.

## Step 3: Independently OCR both tiny crops with ONE ONNX load

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && .venv\Scripts\python.exe back_digit_compare_onnx.py --threads 4 --show-digits
```

The printed OCR digits will be private. Without `--show-digits` the tool
only reveals numeric-format validity and a same/different/not-comparable flag.

This test uses the installed `en_PP-OCRv5_mobile_rec_onnx`, **not** the
slower EasyOCR Arabic model. Its model takes English/digit line crops, not
a complete back-side Urdu address.

## Interpretation

`SAME_OCR_NOT_PROOF_OF_SAME_ADDRESS` says the newly OCR'd strings match,
NOT that an address or actual printed number is verified.

`DIFFERENT_OCR_NOT_PROOF_OF_ERROR` means the new model found different
numbers between the two separately selected crops, which may be legitimate
or an OCR error.

`INCOMPLETE_OR_AMBIGUOUS_OCR_MANUAL_REVIEW` means one model result is not
exactly 1..6 ASCII numeric glyphs. Manually inspect crop, contrast, and image.

Never replace a back-side Chak number just to match the other address,
to match a regional geographic reference, or because a single OCR model
decided it was valid. Human original-image verification is mandatory.

## Front-side recognition remains separate

Use `front_crop_gui.py` for front Name, Father Name and 13-digit CNIC ID.
Only those front crops go to `front_ppocrv5_english_onnx.py` with
`--name`, `--father` or `--cnic`. The new `--digits` switch is ONLY
for short back-side Chak-number text; it does not apply 13-digit CNIC
format checks to these short numeric fields.

**Privacy:** no private text files, network OCR requests, automatic
corrections, or model upload. All original images and generated crops
stay on the PC. The 2025 sample crop layout from the earlier tool
may not fit other versions; manual visual box confirmation is required.
