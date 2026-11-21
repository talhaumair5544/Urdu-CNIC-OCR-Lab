# Sixth independent Urdu OCR test — EasyOCR Arabic-g1 recognizer

**Status: new experiment; untested on your CNIC until Termux run.**
Private Urdu CNIC address line crops remain only on the mobile device.

## Why EasyOCR?

The five recognizers already tried on the same phone each missed important
Nastaliq words or digits. For example, UTRNet-Small at both 320px and 400px
misread a permanent-address numeric field, while Indra was fast but wrong.

Official EasyOCR supports `ur` with the Arabic-script **arabic_g1** trained
recognizer (ResNet CNN + bidirectional LSTM + CTC). It uses a different trained
checkpoint, unlike PaddleOCR and the preceding models.

Sources:
- Official release: https://github.com/JaidedAI/EasyOCR/releases/download/pre-v1.1.6/arabic.zip
- Character dictionary / checkpoint MD5: https://github.com/JaidedAI/EasyOCR/blob/master/easyocr/config.py
- Original generation1 neural model: https://github.com/JaidedAI/EasyOCR/tree/master/easyocr/model
- Apache-2.0 licence saved as `third_party_licenses/EASYOCR_APACHE2.txt`.

### How it runs on Android

On Termux, full `easyocr` may require unavailable or complicated
`torchvision` and computer vision dependencies. We use the upstream
generation1 model's *same layer code*, copied from upstream model.py/modules.py
under Apache-2.0, without its unnecessary torchvision import.
`easyocr_arabic_config.py` preserves the official Arabic trained alphabet
**in the exact original order**, and its weight file hash.

**This is not a new trained model or a newly fine-tuned OCR.** It is simply
the published EasyOCR pretrained model with a small recognition-only runner.

## Install ONLY public weights

```bash
cd ~/Urdu-CNIC-OCR-Lab && git pull --ff-only && python -m unittest discover -s tests -v && bash scripts/setup_easyocr_urdu_termux.sh
```

The installer downloads the official Arabic ZIP from JaidedAI's release,
extracts *only* `arabic.pth` and checks the published MD5
`993074555550e4e06a6077d55ff0449a`. If the checksum differs, it FAILS
rather than loading a substitute checkpoint. There is no image upload,
no `easyocr` pip install, and the installer reuses Termux PyTorch/NumPy/Pillow.

## Recognition test

```bash
python easyocr_urdu_line.py \
  --line outputs/utrnet_line_crops/current_1.png \
  --line outputs/utrnet_line_crops/current_2.png \
  --line outputs/utrnet_line_crops/permanent_1.png \
  --line outputs/utrnet_line_crops/permanent_2.png \
  --threads 2 --max-width 960 --show-text
```

`--show-text` reveals private OCR words ONLY in the phone terminal. Redact
identity details before sharing any captured output. Without it, only length
and CPU inference duration are shown. The program does not write addresses
or OCR images to disk or send them to the Internet.

The script shows two *candidate presentations*:
- `PRIVATE RAW CTC`: character sequence emitted by EasyOCR recognition.
- `PRIVATE RTL REVIEW`: approximate Arabic-script visual reordering based
  on the local bidirectional helper (the original EasyOCR uses bidi.get_display).

Because text terminals render Arabic/Urdu in different directions, candidates
are **not** automatically chosen by length, plausibility, geography or model
score. Check the image itself to decide if either is correct.

Default image processing preserves original height 64px, grayscale, bicubic
resize with edge padding, and uses a 960px maximum width. This is independent
of the published EasyOCR image detection pipeline. For smaller/faster tests
`--max-width 640`, and for wider experiments `--max-width 1280` can be
tried. Changing widths can alter recognition accuracy in either direction.

## Acceptance criteria

A result is usable only if you verify every original-image place name,
locality, post office, tehsil, district and **ALL digits** across varied CNICs.
No model can infer the current address from the CNIC registration prefix.
Never silently replace, invent or auto-approve address fields. Report error
rates (character error rate, digit exact match, line exact match) on an
authorized eval set before any deployment. SecureEntry production remains
untouched.
