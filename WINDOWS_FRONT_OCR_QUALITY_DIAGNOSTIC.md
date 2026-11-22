# Offline Windows CNIC FRONT OCR: accuracy diagnostic (English PP-OCRv5)

The supplied front-OCR console output from the Windows lab showed:
- Name: 12 OCR characters in 15.8 ms, but visible spelling/spacing errors.
- Father name: 15 OCR characters in 15.4 ms, multiple incorrect characters.
- CNIC number: 14 OCR characters in 15.9 ms; the built-in 5-7-1 or
  13-digit syntactic check returned **False**.
- Long ONNX Runtime warnings about `Removing initializer` were nonfatal
  unused graph initializer warnings, not proof of a failed model load.

A syntactically valid 13-digit number cannot be considered a verified
identity, and invalid formats MUST NOT be silently converted by copying
digits from the source image or by truncating unrecognized output.

## Use the three EXISTING local crops — NO GUI or fresh image selection

One Windows CMD command:

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && git pull --ff-only && .venv\Scripts\python.exe -m unittest discover -s tests -p "test_front_ocr_quality_diagnostic.py" -v && .venv\Scripts\python.exe front_ocr_quality_diagnostic.py --threads 4 --show-text
```

The script uses the private, already locally saved:
- `outputs\front_crops\name.png`
- `outputs\front_crops\father.png`
- `outputs\front_crops\cnic.png`

It reads each with the installed official English PP-OCRv5 ONNX
recognizer, loading the model **only once** for all three fields and
using three IN-MEMORY image modes:
- `original` (unaltered crop)
- `gray_auto` (grayscale with autocontrast)
- `contrast_bw` (grayscale with binary threshold)

Each is checked at **two recognition widths, 960 and 1280** (unless
the model forces a fixed width). These are variants of the SAME OCR
model, **not** independent model verification. A different width can
help distinguish aspect-ratio/CTC resizing problems from low-quality
input text.

With `--show-text` it prints the raw private OCR for each variant
only to the local Windows terminal. Without it, it prints timing, raw
character counts, number of distinct variants and CNIC format flags,
but NEVER prints an individual's name or identity number.

The run also prints original crop dimensions and warns if a crop is too
tiny or extremely wide, because wrong/missing field margins, tilted or
blurred image, and multiple labels in one rectangle can compromise
recognition. It does not claim that these are definitely the cause.

## Interpreting output

- NAME and FATHER: compare the original card text by eye. Do NOT take
  a model majority vote as the person's correct name, and do NOT use
  dictionaries to alter anyone's name.
- CNIC: correct syntax is EXACTLY 13 ASCII digits with no hyphens, or
  a `5-7-1` hyphen pattern. Syntax is **not evidence** of a correct
  13-digit number. All 13 printed digits require original-image review.
- If 960/1280 width and grayscale variants do not materially improve
  results, the next step is visual crop-boundary inspection and possibly
  a genuinely different offline recognizer, not more blind filtering.
- The diagnostic uses `log_severity_level=3` on its ONNX session to
  suppress repeated nonfatal unused-initializer warnings.

No OCR content is saved to JSON/logs, no model/personal photo uploaded,
no automatic digits, spelling substitutions or identity verification.
All the real images remain local in Git-ignored `outputs\front_crops\`.
The separate production `C:\FastEntrySystem` is not changed or compiled.

## Privacy note

If sharing the result in a chat, redact identifying text and any full
CNIC number. Numeric format flags and variant disagreement summaries
are enough to diagnose the next step.
