# UTRNet-Small vs Large: on-device Urdu OCR speed experiment

**Purpose:** A lighter printed-Urdu recognition model may be more practical than
Large's HRNet on the same Android CPU. This is **not** a claimed accuracy or
speed improvement until tested. This lab is separate from SecureEntry.

## Confirmed upstream provenance

- Author official code: https://github.com/abdur75648/UTRNet-High-Resolution-Urdu-Text-Recognition
- Original authors' README: `UTRNet-Small` trained weights Google Drive file ID `185hvyFRfGxe4ohV-oafy_GXnl895hxtY`.
- Google Drive file metadata checked 21 Nov 2026: `best_norm_ED.pth`, 42,949,253 bytes (about 41 MiB). Filename is identical to Large's; **keep them in separate directories**.
- Authors' UTRNet paper defines Small as `UNet` feature extractor; Large as `HRNet`; both have RNN/CTC. This script configures `UNet + DBiLSTM + CTC` with `output_channel=512`, and uses official weights with strict state-dict checking.
- **Research-only/noncommercial model/code license**; ask authors before any production use.

## Run in Termux

Original UTRNet source and Python torch dependencies from the Large setup can
be reused. The download is a model file, never a CNIC photo.

```bash
cd ~/Urdu-CNIC-OCR-Lab && git pull --ff-only
mkdir -p models/utrnet-small
python -m gdown "https://drive.google.com/uc?id=185hvyFRfGxe4ohV-oafy_GXnl895hxtY" -O models/utrnet-small/best_norm_ED.pth
ls -lh models/utrnet-small/best_norm_ED.pth
python -m unittest discover -s tests -v
python utrnet_small_infer.py --line outputs/utrnet_line_crops/current_1.png --mode fast --img-width 320 --threads 2
```

Once the Small checkpoint is verified to load, compare with the **same
320px Urdu text line** using the Large reader. Do not compare total seconds
across devices/sessions without recording model load and thermal conditions.

```bash
python utrnet_large_infer.py --line outputs/utrnet_line_crops/current_1.png --mode fast --img-width 320 --threads 2
```

For accuracy review on the phone, append `--show-text` locally to both scripts.
**Do not paste or upload unredacted CNIC addresses, numbers, faces or images.**
Neither script sends a network request or saves OCR text.

The CLI runs per line and accepts repeated `--line` options, keeping one model
instance loaded for several lines. Use `--profile` with fast mode to identify
the UNet and LSTM time breakdown.

## Safe interpretation

UTRNet Small may produce different characters than Large. Neither original
Small nor Large is ground truth. Compare with the human-checked source crop,
then calculate exact line accuracy/CER across varied cards; preserve raw OCR.
Historical registration prefix does not establish a current/permanent address.
