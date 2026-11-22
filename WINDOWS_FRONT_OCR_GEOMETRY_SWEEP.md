# Front CNIC offline OCR: actual geometry / CTC-width diagnostic

The Windows 3-field quality run passed all 11 synthetic tests, but:
- NAME crop geometry 238×96 produced 2 different (unverified) OCR strings.
- FATHER crop geometry 383×85 produced 3 different strings; the thresholded
  variant looked more legible, but no complete identity spelling was approved.
- CNIC-number crop geometry 297×92 produced **zero** OCR strings matching the
  expected 5-7-1 or 13-digit syntax across the 6 attempts.
- Inference was generally 9–11 ms per field/variant.
- The 960 and 1280 settings had identical outputs on every field.

## Root-cause insight: max-width is just a cap, not target text width

The recognizer computes the actual input width using the observed aspect
ratio and 48px recognition height, padded to a multiple of 32. For the
saved 297×92 CNIC crop:

| Variant | ONNX input width | Occupied visual content | Right-hand zero padding |
|---|---:|---:|---:|
| Original ×1 | 320 | 155px | 165px |
| Horizontally stretched ×2 | 320 | 310px | 10px |
| Horizontally stretched ×3 | 480 | 465px | 15px |

With the original crop, max-width=960 and max-width=1280 both give
**the exact same effective width: 320px**. Those two earlier tests were
NOT independent text-width configurations.

A simple width cap change alone does not improve recognition of this
crop. Whether a distorted, horizontally stretched image helps is an
**experiment**: changing glyph shapes may degrade recognition instead.
The output should guide later preprocessing or model choice, not silently
provide automatically accepted text.

## Run on the EXISTING saved front crop images (no new GUI)

Windows CMD:

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && git pull --ff-only && .venv\Scripts\python.exe -m unittest discover -s tests -p "test_front_ocr_geometry_sweep.py" -v && .venv\Scripts\python.exe front_ocr_geometry_sweep.py --threads 4 --show-text
```

Tests: 11 synthetic unit tests, including privacy and actual content width.
These test files do not include names or identity numbers.

The tool reads the existing ignored:
```text
outputs\front_crops\name.png
outputs\front_crops\father.png
outputs\front_crops\cnic.png
```

It loads the *existing* PaddleOCR English ONNX recognizer only ONCE and
runs 3 in-memory horizontal factors (1×, 2×, 3×), each with 3 in-memory
preprocess modes (original, grayscale, threshold) across the three fields.
That is 9 model inferences per field, 27 total, with no downloaded weights.

The output prints: selected factor, actual ONNX tensor width, used
content width, right-hand padding, inference milliseconds, character count
or 13-digit syntax flag, and (only with `--show-text`) private raw OCR.

Even if the 13-digit syntax passes, **all 13 digits must be verified
against the original photograph**. Name/Father spelling must be checked
visually; never invent missing letters from likely family names.
If no improvement appears, inspect the original field rectangles and
try an independent offline text recognition model rather than continuing
to test more variations of the same model.

## Boundaries

This is local research: No uploads, private text logs, automatic corrections,
identity confirmation, production database modifications or new EXE builds.
The independent Urdu-CNIC-OCR-Lab and user-local ignored `outputs/`
remain isolated from `C:\FastEntrySystem`.

The model's ONNX shape is printed. If it has a fixed width rather than
dynamic text width, the audit will indicate whether stretching exceeds
the fixed capacity; do not assume the desired tensor can grow.
