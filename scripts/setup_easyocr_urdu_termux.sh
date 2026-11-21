#!/data/data/com.termux/files/usr/bin/bash
# Public EasyOCR Arabic-g1 model only; never reads or uploads CNIC images.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if ! command -v pkg >/dev/null 2>&1; then
  echo "ERROR: Use this setup only on Android Termux." >&2
  exit 2
fi
pkg install -y python-torch python-numpy python-pillow curl
mkdir -p models/easyocr-arabic-g1
python - <<'PY'
from easyocr_urdu_line import DEFAULT_WEIGHTS, weight_is_verified
if DEFAULT_WEIGHTS.is_file() and not weight_is_verified(DEFAULT_WEIGHTS):
    raise SystemExit("ERROR: existing arabic.pth has incorrect MD5. Delete it manually before retry.")
print("Existing verified checkpoint:", weight_is_verified(DEFAULT_WEIGHTS))
PY
if [ ! -f models/easyocr-arabic-g1/arabic.pth ]; then
  echo "Downloading official PUBLIC EasyOCR Arabic/Urdu pretrained zip."
  curl --fail --location --retry 3 --connect-timeout 30 --continue-at - \
    "https://github.com/JaidedAI/EasyOCR/releases/download/pre-v1.1.6/arabic.zip" \
    -o "models/easyocr-arabic-g1/arabic.zip.part"
  python - <<'PY'
from pathlib import Path
from zipfile import ZipFile
import hashlib, os
from easyocr_arabic_config import WEIGHTS_MD5
root=Path("models/easyocr-arabic-g1")
archive=root/"arabic.zip.part"
destination=root/"arabic.pth"
temporary=root/"arabic.pth.part"
with ZipFile(archive) as zf:
    matches=[x for x in zf.infolist()
             if not x.is_dir() and x.filename.rsplit("/",1)[-1]=="arabic.pth"]
    if len(matches)!=1:
        raise SystemExit("ERROR: official archive does not contain exactly one arabic.pth")
    md5=hashlib.md5()
    with zf.open(matches[0]) as source, temporary.open("wb") as target:
        while True:
            block=source.read(1048576)
            if not block: break
            md5.update(block)
            target.write(block)
if md5.hexdigest()!=WEIGHTS_MD5:
    temporary.unlink(missing_ok=True)
    raise SystemExit("ERROR: downloaded model did not match EasyOCR's original MD5")
os.replace(temporary, destination)
archive.unlink()
print("EasyOCR pretrained weights validated, bytes:", destination.stat().st_size)
PY
fi
python - <<'PY'
import torch
from easyocr_arabic_config import CHARACTERS
from easyocr_arabic_puretorch import Model
from easyocr_urdu_line import DEFAULT_WEIGHTS, weight_is_verified
if not weight_is_verified(DEFAULT_WEIGHTS):
    raise SystemExit("ERROR: EasyOCR checkpoint integrity failed")
model=Model(1,512,512,len(CHARACTERS)+1)
weights=torch.load(DEFAULT_WEIGHTS,map_location="cpu",weights_only=True)
if isinstance(weights,dict) and isinstance(weights.get("state_dict"),dict):
    weights=weights["state_dict"]
if all(key.startswith("module.") for key in weights):
    weights={key[len("module."):]:val for key,val in weights.items()}
model.load_state_dict(weights,strict=True)
print("SUCCESS: EasyOCR Arabic-g1 weights loaded strictly, classes:",len(CHARACTERS)+1)
print("Model bytes:",DEFAULT_WEIGHTS.stat().st_size)
PY
echo "READY. OCR stays offline. Use easyocr_urdu_line.py for private line tests."
