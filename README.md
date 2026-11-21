# Urdu CNIC OCR Lab

Independent Urdu OCR experiments. This repository does not contain or modify the SecureEntry application.

## Phase 1: Android Termux baseline

Install:
```bash
pkg install python tesseract curl -y
mkdir -p "$PREFIX/share/tessdata"
curl -fL "https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/main/urd.traineddata" -o "$PREFIX/share/tessdata/urd.traineddata"
tesseract --list-langs
```

Ensure both `urd` and `eng` appear in available languages.

Run against a test image stored privately on the device:
```bash
cd ~/Urdu-CNIC-OCR-Lab
python ocr_cli.py "$HOME/storage/shared/Download/test-back.jpg" --side back
```

You may use `--side front`, `--psm 6 11 3`, or `--save` for a local JSON comparison under ignored `outputs/`. Replace the example image name with the actual name.

**Privacy**: Do not commit or share genuine CNIC images, identifiers, addresses or raw OCR results. Only redacted examples or synthetic samples should go into discussions or GitHub.

Tesseract `tessdata_best/urd` is a pretrained *baseline*, not a new CNIC-trained model. Its recognition quality, especially for Nastaliq and low-quality CNIC photos, must be measured on real redacted samples before choosing fine-tuning or a different OCR engine. Python command runs in **Termux**, not Pydroid, because the Tesseract executable is installed inside Termux.

