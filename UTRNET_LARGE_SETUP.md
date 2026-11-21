# UTRNet-Large: independent printed-Urdu CNIC research benchmark

**Status:** original Large architecture line runner + operator-review crop tool prepared, but **the Large checkpoint is not yet present**. Image OCR accuracy has **not** been measured. Separate from SecureEntry.

Author original project: https://github.com/abdur75648/UTRNet-High-Resolution-Urdu-Text-Recognition

## Requirements and privacy
- Official author model uses **HRNet + DBiLSTM + CTC** for **single Urdu text lines**, *not entire CNIC photos*. Original read.py flips the image horizontally, scales to 32x400, pads and decodes CTC. This lab implements those key transformations for the official Model class.
- Author's license is **noncommercial research**. The model, data and code must not be copied into SecureEntry production without explicit permission.
- **Do not upload real CNIC, private names or addresses** to GitHub, Google Colab, Hugging Face Spaces or a public benchmark. Test directly on the phone.
- `models/` and `outputs/` stay excluded from Git history.
- **Warning:** unlike the real Large model, the author's Hugging Face demo UrduOCR-UTRNet uses a UNet_FeatureExtractor (not HRNet) and its best_norm_ED.pth must **not** be assumed to be UTRNet-Large.

## Step 1: install Termux runtime and original authors' source

```bash
cd ~/Urdu-CNIC-OCR-Lab && git pull --ff-only
bash scripts/setup_utrnet_large_termux.sh
```

If `torch` fails to import, **stop** and share only the dependency error. Termux has a python-torch package on some mirrors, but its importability and performance depend on device/version.

## Step 2: get official Large pretrained weights (research only)

Official author's UTRNet-Large weights are linked from the author's GitHub README (Google Drive file ID `1xXG7vsSePBw4vtapIEdPWEZ-qrbR9Q9K`). The Hugging Face `abdur75648/UTRNet-Large` repository only contains a model card and **does not contain a .pth file** (as checked on 21 Nov 2026).

For the author's Google Drive checkpoint:

```bash
cd ~/Urdu-CNIC-OCR-Lab
python -m pip install gdown
mkdir -p models/utrnet-large
gdown --id 1xXG7vsSePBw4vtapIEdPWEZ-qrbR9Q9K -O models/utrnet-large/best_norm_ED.pth
ls -lh models/utrnet-large/best_norm_ED.pth
```

If Google Drive refuses automated download, use the author's README link in a browser and copy the downloaded .pth manually to `models/utrnet-large/best_norm_ED.pth` within Termux. Do not rename an unrelated model into this filename.

## Step 3: inspect and correct line crops (no OCR, private local file)

```bash
cd ~/Urdu-CNIC-OCR-Lab
python line_crop_tool.py --image "$HOME/storage/shared/DCIM/Restored/CamScanner 01-28-2025 15.15_3.jpg"
termux-open outputs/utrnet_line_crops/overview.jpg
```

Default line rectangles are **initial unverified hypotheses** based on one screenshot. They are not guaranteed accurate. Correct via `--box`, each repeated for one line; normalized `x,y,width,height` from 0 to 1:

```bash
python line_crop_tool.py --image "$HOME/storage/shared/DCIM/Restored/CamScanner 01-28-2025 15.15_3.jpg" \
  --box current_1:0.00,0.04,0.69,0.10 \
  --box current_2:0.00,0.15,0.69,0.10 \
  --box permanent_1:0.00,0.26,0.69,0.10 \
  --box permanent_2:0.00,0.37,0.69,0.10
```

You must inspect overview.jpg and each individual crop. If a line is truncated, contains 2 lines, or includes QR/code patterns, **adjust it before evaluating**. Crops only save locally under ignored `outputs/utrnet_line_crops/`.

## Step 4: run real model on verified line crops

```bash
cd ~/Urdu-CNIC-OCR-Lab
python utrnet_large_infer.py --line outputs/utrnet_line_crops/current_1.png --show-text
```

If more than one line crop is verified, add another `--line ...`. `--show-text` prints PRIVATE recognized text only on your phone. Never post output unredacted. Default mode prints only character length and elapsed CPU inference time.

## Step 5: objective acceptance

Measure independently on authorized, varied samples: Urdu character error rate (CER), whole-line exact-match rate, speed, and refusal/uncertainty. A **blurred image** may be genuinely unreadable. Geographic prefix can rank suggestions but cannot prove addresses or hallucinate missing words.
