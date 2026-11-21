# Offline Phase 4 — Independent Chak digit OCR cross-check

This phase is ONLY in the independent Urdu CNIC OCR Lab, NOT SecureEntry
production. The user has already measured UTRNet-Small at ~2.1 seconds per
line, and EasyOCR Arabic-g1 at ~25–27 seconds per line on Samsung A04s.
Do NOT expect this second-engine step to be fast. It is an OPTIONAL
slow, manual-review aid for a critical numeric disagreement.

## Why it exists

Phase 3's on-device run found a difference between current-address and
permanent-address Chak numbers. That alone is not a ground-truth error:
two addresses may legitimately have different Chak numbers. Previously,
the independently tested EasyOCR output happened to read the same numeric
token in both line crops. We therefore need a repeatable, current,
**image-based model-to-model** comparison without fixing any digit from
Pakistan geography or from the other address.

## First run — one paste in Termux

```bash
cd ~/Urdu-CNIC-OCR-Lab && git pull --ff-only && python -m unittest discover -s tests -p 'test_geo*.py' -v && python geo_digit_verify_offline.py --current-line outputs/utrnet_line_crops/current_2.png --permanent-line outputs/utrnet_line_crops/permanent_2.png --img-width 320 --easy-width 640 --threads 2 --show-digits
```

- Tests are synthetic: no private photo or CNIC is placed in GitHub.
- UTRNet-Small processes BOTH numeric lines first; only then is its
  model released and EasyOCR loaded once for both lines.
- EasyOCR requires the existing official MD5-verified
  `models/easyocr-arabic-g1/arabic.pth` weights.
- UTRNet requires already downloaded official author source and
  Small weights. No downloads are performed by the script.
- `--show-digits` displays private address-related digits on the
  DEVICE ONLY; omit to show agreement flags and token counts without
  showing the actual numeric tokens.
- No private text, images, reference corrections or output files are saved.
  The code does not contact a network service.

## Interpretation

- `INDEPENDENT_ENGINES_AGREE_NOT_VERIFIED`: a matching numeric token in
  UTRNet and EasyOCR on the SAME address's OWN source line, not proof.
- `OCR_ENGINES_DISAGREE_MANUAL_IMAGE_REVIEW`: two OCR engines disagree;
  do not pick a value using a majority vote or geographic examples.
- `UNRESOLVED_MISSING_OR_MULTIPLE_NUMBERS`: a model emitted zero or
  more than one plausible numeric token; unsafe to select automatically.

The cross-address comparison may say `DIFFERENT` on UTRNet while EasyOCR
shows `SAME_NOT_VERIFIED`. This is a useful discrepancy detector, not
evidence that an address must be the same. Review current and permanent
separately, always checking the **original image**.

This script makes no approval decision, does not change a number like
114 to 174, and does not store an OCR result. It works on LOCAL already
cropped images. The operator can use `python geo_review.py` later for
explicitly approved text.

UTRNet author's noncommercial research licence applies. EasyOCR port
retains Apache-2.0 notices. Use legal and licensed components for any
future production SecureEntry deployment.
