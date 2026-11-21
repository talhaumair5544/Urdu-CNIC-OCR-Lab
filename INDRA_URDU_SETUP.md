# Indra OCR RTL recognizer: third independent Urdu CNN/CTC benchmark

PP-OCRv5 Arabic/Urdu ONNX failed to read one long Nastaliq address line
accurately after aspect-ratio correction, crops, background cleanup,
and 960/1280-pixel stretching (80 unit tests passed; that does NOT mean
model accuracy passed). UTRNet-Small produced mostly readable output at
~2.3 sec per line, with some dangerous numeric and district errors.
Large took ~22 sec per line at 320 px.

This experiment uses the independently developed **Indra OCR rec_rtl.onnx**,
a dedicated right-to-left recognition model supporting Urdu, Arabic, Persian,
Pashto, Kurdish and Hebrew. Official author repository:
https://github.com/datalab-to/indra
Model files: https://huggingface.co/datalab-to/indra-ocr

## Source and license cautions

- Source code: Apache 2.0, with original vendor RTL bidi routine copied
  (with attribution) as `vendor_indra_rtl.py`.
- Model weights: **modified OpenRAIL-M**, with conditions and restrictions
  including commercial-use limits. The original vendor states research and
  personal usage is allowed; commercial eligibility depends on its license.
  Read locally downloaded `models/indra-rtl/LICENSE` and review terms.
- This is for PRIVATE, local evaluation only. **Do not embed in SecureEntry
  production** until licensing and real image accuracy are approved.
- Author documents Linux aarch64 on Python 3.10–3.13, but NOT Android
  Termux Python 3.14. Direct ONNX Runtime is used here to avoid full Indra
  Python dependencies. Success is NOT guaranteed until tested on the phone.

## Setup on Android Termux

```bash
cd ~/Urdu-CNIC-OCR-Lab && git pull --ff-only && python -m unittest discover -s tests -v && bash scripts/setup_indra_rtl_termux.sh
```

It downloads only public model files from the pinned `v1.1.0` revision:
`rec_rtl.onnx`, `meta.json`, and `LICENSE`. It validates the ONNX model's
actual `x`/`widths` inputs, `ids`/`conf`/`lengths` outputs and
RTL vocabulary. Existing Termux onnxruntime, Pillow and numpy are reused.

**Private CNIC image crops are never uploaded.** The downloader never reads
`outputs/`; its only remote requests are for the public model files.

## First simple inference

```bash
python indra_urdu_onnx.py --line outputs/utrnet_line_crops/current_1.png --threads 2
```

The default prints only counts, latency and model score, no private OCR.
To compare to visible crop locally, append `--show-text` (redact screenshots
before sharing). If you want a second non-destructive background test, append
`--threshold 145` or `--threshold 170`. Never use cleaned output without
visually checking dots/descenders.

## All four local Urdu line images

```bash
python indra_urdu_onnx.py \
 --line outputs/utrnet_line_crops/current_1.png \
 --line outputs/utrnet_line_crops/current_2.png \
 --line outputs/utrnet_line_crops/permanent_1.png \
 --line outputs/utrnet_line_crops/permanent_2.png \
 --threads 2 --show-text
```

This is line OCR only, no layout detection. Because cropped line source has
some security pattern and next-line bleed, text quality may differ from
official Indra full-page pipeline and its detector/mask. Our Pillow resize
is an approximation of the author's OpenCV preprocessing. A model score is
NOT a calibrated probability of being correct.

Criteria for acceptance:
- District, tehsil, post office and locality text compared with source image
- Critical digits match source image, independently confirmed by operator
- Speed (single session) and exact line accuracy across many authorized cards
- No inferred address from registration prefix; no automatic corrections

If results remain poor, STOP switching random general-purpose models.
Prefer domain-specific fine-tuning on an authorized, redacted CNIC text-line
training set and systematically verified evaluation data.
