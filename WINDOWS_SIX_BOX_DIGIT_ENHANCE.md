# Windows saved-digit enhancement recheck (no recropping)

The user's independent Urdu-CNIC-OCR-Lab already has a complete six-box
CNIC back-side session. An offline PP-OCRv5 English model recognized:
- **Box 3** (current address Chak number): a clean numeric OCR string.
- **Box 6** (permanent address Chak number): `Pu174`, containing a possible
  numeric substring plus non-digit OCR noise. The complete raw output is
  NOT a valid number-only OCR reading.

The extra letters can originate from background patterns, neighboring
handwriting/Urdu print, segmentation, or ordinary OCR hallucination.
They do not prove the number itself is right or wrong.

## Single CMD command to test existing local number crops

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && git pull --ff-only && .venv\Scripts\python.exe -m unittest discover -s tests -p "test_six_box_digit_enhance.py" -v && .venv\Scripts\python.exe six_box_digit_enhance.py --latest --threads 4 --show-digits
```

- Uses the latest complete session from `outputs\multi_box_crops\session_*`.
- Inside it selects the newest complete `digit_checks\check_*\` run and
  its `current.png` and `permanent.png`, which were **already manually
  cropped and confirmed** by the operator.
- NO GUI, new image crop, model download or public network OCR request.
- Loads the same official English PP-OCRv5 ONNX model ONCE.
- Each of the two tiny crops is tested with THREE in-memory variants:
  `original`, `gray_auto` and `contrast_bw`.
- Output includes each variant's model inference milliseconds, full
  original raw OCR (only with `--show-digits`) and possible digit substring.
- The original `Pu174` is never silently changed to `174`.
  A substring is NOT a reliable verified printed number. If the model
  prints multiple digit groups (or none), no candidate is extracted.
- Even when multiple contrast variants print the same digits, these are
  NOT independent models and model agreement does not certify any value.
- The script does **not** save OCR output, images or an accepted record.
  Everything runs locally inside the user PC's ignored session folders.

## Interpreting results

`CLEAN_OCR_STRING_STILL_UNVERIFIED`: one variant returns exactly 1–6
ASCII digits, without letters. Still manually verify the ORIGINAL IMAGE.

`NON_DIGIT_NOISE_NEEDS_IMAGE_REVIEW`: e.g. raw OCR `Pu174`. The printed
numeric substring `174` is tentative; non-digit output remains an error.

`OCR_VARIANTS_DISAGREE_MANUAL_REVIEW`: grayscale/contrast versions do
not agree. Do not choose a value by majority vote, regional example, or
by copying the other address's number.

`CLEAN_NUMERIC_VARIANT_EXISTS_NOT_VERIFIED`: one or more variants yielded
digit-only text; still not sufficient for automatic saving.

If the noisy prefix persists, revisit the previously saved Box 3 and Box 6
crops to check whether their rectangles include enough background or a
neighboring Urdu letter. Re-cropping is optional; it should not overwrite
the initial OCR results.

## Privacy and production safeguards

CNIC photos, crops and complete OCR results never go to GitHub, a hosted
OCR service or SecureEntry production. The code keeps raw words and
digits in process memory and prints only upon explicit `--show-digits`.
No automatic edits to the current/permanent address, Chak number, or
Geo SQLite. Original printed digits must always be approved by an operator.
