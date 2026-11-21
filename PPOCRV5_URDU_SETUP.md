# Phase 3: PaddleOCR PP-OCRv5 Arabic/Urdu ONNX (Android Termux)

**Goal:** Independently benchmark a THIRD neural recognizer on the four
already inspected Urdu CNIC line crops. This is not a replacement or a claim
of measured accuracy yet. Does NOT touch SecureEntry.

## Verified model provenance

- Official PP-OCRv5 multilingual source: https://www.paddleocr.ai/latest/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5_multi_languages.html
- Official model released as Apache-2.0 ONNX (about 8.0 MB):
  https://huggingface.co/PaddlePaddle/arabic_PP-OCRv5_mobile_rec_onnx/tree/main
- Official PaddleOCR character dictionary, 747 symbols, checked into this
  repository under `reference/models/ppocrv5_arabic_dict.txt`:
  https://github.com/PaddlePaddle/PaddleOCR/blob/main/ppocr/utils/dict/ppocrv5_arabic_dict.txt
- Termux currently packages `python-onnxruntime` on some repository mirrors:
  https://github.com/termux/termux-packages/issues/31634
- Original PaddleOCR postprocessing uses **CTC with blank index 0**, removes
  adjacent duplicate indices, and for Arabic-script visual order reverses
  character order **except contiguous Latin/numeric runs**. Our runner mirrors
  that algorithm. Source:
  https://github.com/PaddlePaddle/PaddleOCR/blob/main/ppocr/postprocess/rec_postprocess.py
- This is a line recognition-only model. Use checked one-line crops; the
  existing 2025 CNIC profile is a SAMPLE, not valid for every CNIC design.

## Mobile setup (public model download only)

```bash
cd ~/Urdu-CNIC-OCR-Lab && git pull --ff-only && bash scripts/setup_ppocrv5_urdu_termux.sh
```

This installs `python-onnxruntime`, NumPy, Pillow, curl and downloads only
**public ONNX model weights** into ignored `models/ppocrv5-urdu/inference.onnx`.
The setup validates that ONNX Runtime can load the actual model.

If your mirror cannot install `python-onnxruntime`, stop and report the
package error; do NOT use `pip install paddlepaddle` on Termux by assumption.

## Private one-line test

```bash
cd ~/Urdu-CNIC-OCR-Lab && python -m unittest discover -s tests -v
python ppocrv5_urdu_onnx.py --line outputs/utrnet_line_crops/current_1.png --threads 2
```

The default prints only processing duration, image width and character
count—**not** any private recognized text. For local accuracy comparison
with the image, add `--show-text`. Redact personal details before sharing.

## All four Urdu lines

```bash
python ppocrv5_urdu_onnx.py \
 --line outputs/utrnet_line_crops/current_1.png \
 --line outputs/utrnet_line_crops/current_2.png \
 --line outputs/utrnet_line_crops/permanent_1.png \
 --line outputs/utrnet_line_crops/permanent_2.png \
 --threads 2 --show-text
```

Preprocessing follows official PaddleOCR recognition:
BGR 3x48x(variable width), bicubic? **Pillow bilinear approximation** to
OpenCV INTER_LINEAR, image normalization `(pixels/255-0.5)/0.5`, and
right-side zero padding. Default width cap is 960. Models with fixed width
force the model width instead; dynamic models preserve line aspect ratio
up to the cap. This is not byte-for-byte identical to OpenCV.

If you suspect direction issues, `--raw-visual-order` prints CTC output
without official Arabic-script reordering, for debugging only.

## Evaluation criteria

- Compare OCR strings **directly to visible original crops**, not only to
  UTRNet results.
- Check all address digits, `تحصیل`, `ضلع`, village and post office terms.
- Record exact line match, character error rate (CER) and inference latency
  on the same phone for varied authorized cards.
- It is possible for both UTRNet and PaddleOCR to read the same digit
  incorrectly. Avoid automatically rewriting names/addresses or inferring
  missing text from the 5-digit CNIC registration prefix.
- Use only local, consented personal documents. Do not upload CNIC photos,
  OCR output, check digits or private fields to GitHub or public demo sites.

## Model choice gate

**PP-OCRv5 is a candidate, NOT a validated winner.** It is Apache-2.0
licensed, unlike the non-commercial UTRNet author model. Prefer it for
production only after independently testing its Urdu Nastaliq address OCR
quality and on-device speed. All input images and output text remain local.
