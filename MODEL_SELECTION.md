# CNIC OCR: Three-engine selection (research design, 2026-11-21)

**Status:** selected candidates only; heavy neural models are **not installed, trained, or benchmarked** yet.
This repository is independent of SecureEntry. Never modify production software or data.

## 1. Urdu back-address recognizer — accuracy-first shortlist

**First benchmark candidate: UTRNet-Large** (authors' printed-Urdu high-resolution recognizer).
- HRNet multi-scale high-resolution features + deep bidirectional LSTM + CTC prediction.
- Official model and source: https://huggingface.co/abdur75648/UTRNet-Large and https://github.com/abdur75648/UTRNet-High-Resolution-Urdu-Text-Recognition
- Run recognition on separately detected/cropped **Urdu text lines**, not the whole CNIC image with QR, patterns, and unrelated fields.
- Authors' reference pipeline specifies Python 3.7/PyTorch/CUDA; this is **not plug-and-play on Android Termux/Pydroid**. Validate local inference on a supported PC and explore an independently tested ONNX conversion/native Android runtime only if necessary.
- Original implementation/models are restricted to non-commercial research without explicit author permission. Do not integrate into commercial or production deployment before licensing.
- UTRNet-Large has more capacity than Small but may be slower/larger. No CNIC-specific reliability is demonstrated yet.

**Second benchmark candidate: UTRNet-Small.**
- Same specialist Urdu recognition research lineage, a lighter inference comparator.
- Source: https://huggingface.co/abdur75648/UTRNet-Small
- Use the same line crops and evaluate relative CER/WER and latency.

**Third candidate: PaddleOCR v5 multilingual Urdu recognition.**
- `arabic_PP-OCRv5_mobile_rec` includes Urdu support; can be paired with text-line detector `PP-OCRv5_mobile_det`.
- Better documented mobile deployment route but must be benchmarked on the same CNIC lines; lighter does not necessarily mean more accurate.
- Source: https://www.paddleocr.ai/latest/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5_multi_languages.html

**Fail-safe rule:** if text is illegible or 2 models disagree, retain observed OCR and require operator confirmation. Reference data only suggests spellings; no words or address components may be fabricated from the identity prefix.

## 2. English, digits and fixed front fields

**Candidate:** `en_PP-OCRv5_mobile_rec` for English names / father names and numeric strings.

- CNIC digits: crop a dedicated ROI, grayscale/resize/sharpen judiciously, run digit-constrained OCR or beam decoding, normalize only OCR-visible separators, require exactly 13 digits, and report a read error otherwise.
- The five-digit prefix hint can be retrieved **only after the digits have been recognized from the image**. It is not a way to predict missing digits.
- Keep each recognized field's original output and evidence; names never rewritten from geographic references.
- Front/back outputs must not be printed into logs or committed to Git.

Sources: https://www.paddleocr.ai/main/en/version3.x/module_usage/text_recognition.html

## 3. Matching engine

**Implementation:** user-supplied source tables + normalized Urdu character comparisons + RapidFuzz (fast matching, MIT licence) + bounded locality index.

- `reference_lookup.py` provides a stdlib fallback using `difflib.SequenceMatcher`.
- `prefix5_hints.py` returns 3-digit historical district and 5-digit locality candidates from the supplied tables, plus tehsil vocabulary for that source district.
- Stage regional candidates first as a **search priority**, not a hard address constraint, even when the registration prefix is valid.
- Score alternative spellings with string similarity and actual OCR visual evidence. Match score is not OCR confidence.
- For a clearly observed district name on the back, prefer that visible text over the registration prefix; if conflicting, flag the mismatch for operator review instead of rejecting a legitimate current/permanent address.
- Post-office, Chak and village references are context only. Missing names or numbers must not be invented.
- Only after operator approval may a proposed spelling be chosen for final edited fields; the original remains available.

Source: https://github.com/rapidfuzz/RapidFuzz

## Pipeline and latency

1. Front/back image quality + perspective/orientation correction; independently crop fields.
2. Front English+digits recognizer and back Urdu detector/recognizer can run independently / in parallel on a supported machine.
3. Parse 5-digit prefix from a valid visual CNIC read to rank reference candidates (not to generate address).
4. Apply language-aware fuzzy matching only on low-confidence **observed text**, keep top options.
5. Output: `raw_ocr`, `geographic_candidates`, `requires_review`, `approved_text`. Never silently replace original.
6. Cache model instances in memory, batch lines, use mobile variants for inference, and measure latency on target hardware. Do **not** claim numeric latency before a benchmark.

## Android implementation caveat

Termux/Pydroid can edit code and run the existing Tesseract baseline and stdlib reference matching. The official PaddleOCR Python/PaddlePaddle runtime is not guaranteed installable on Android/Termux: do **not** blindly `pip install paddlepaddle` and claim success. For Android on-device deployment, a separate Paddle Lite/native runtime or compatible converted model must be proven; for initial accuracy benchmarking use a Windows/Linux computer with supported dependencies.

Android deployment reference:
https://www.paddleocr.ai/latest/en/version3.x/inference_deployment/cross_platform/android_deployment.html

## Measurement and acceptance

Record per-field exact-match rate, CER/WER for Urdu, false auto-correction count (must be zero), unknown/abstain rate, and processing latency. Evaluate on **multiple different images and districts**, not repeated resizing of a single image. If a crop is illegible or every recognizer disagrees, report `UNREADABLE - REVIEW`. No OCR architecture can guarantee 100% correctness on arbitrarily blurred or occluded pixels.
