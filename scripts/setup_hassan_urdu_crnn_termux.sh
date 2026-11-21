#!/data/data/com.termux/files/usr/bin/bash
# Fetch only the PUBLIC original 2026 multi-font Urdu CRNN line checkpoint.
# This does NOT upload or inspect private CNIC images/addresses.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if ! command -v pkg >/dev/null 2>&1; then
  echo "This installer is for Android Termux only." >&2
  exit 2
fi
pkg install -y python-torch python-pillow python-numpy curl
OUT="$ROOT/models/hassan-urdu-crnn-line"
mkdir -p "$OUT"
FILE="$OUT/best_urdu_crnn_lines.pth"
URL="https://raw.githubusercontent.com/hassan-mhrq/Urdu_OCR_Project_R/main/checkpoints/model_lines/best_urdu_crnn_lines.pth"

if [ ! -s "$FILE" ] || [ "$(wc -c < "$FILE")" -lt 64000000 ]; then
  echo "Downloading public multi-font Urdu line checkpoint (~65 MB)."
  curl --fail --location --retry 3 --connect-timeout 25 "$URL" -o "$FILE.part"
  COUNT=$(wc -c < "$FILE.part")
  if [ "$COUNT" -lt 64000000 ]; then
    echo "Unexpected checkpoint size ($COUNT); download may be incomplete." >&2
    rm -f "$FILE.part"
    exit 2
  fi
  mv "$FILE.part" "$FILE"
fi

python - <<'PY'
import json
from pathlib import Path
import torch
from hassan_crnn_puretorch import EnhancedUrduCRNN

root = Path("models/hassan-urdu-crnn-line")
model_path = root / "best_urdu_crnn_lines.pth"
vocab = json.loads(Path("reference/models/hassan_urdu_line_vocab.json").read_text(encoding="utf-8"))
classes = len(vocab["idx2char"])
model = EnhancedUrduCRNN(vocab_size=classes)
weights = torch.load(str(model_path), map_location="cpu", weights_only=True)
if isinstance(weights, dict) and isinstance(weights.get("model_state_dict"), dict):
    weights = weights["model_state_dict"]
model.load_state_dict(weights, strict=True)
print("Hassan Urdu CRNN verified: strict state-dict loaded; classes=", classes)
print("Checkpoint bytes:", model_path.stat().st_size)
print("Torch version:", torch.__version__)
PY

echo "READY. CNIC images stay on phone."
echo "Run: python hassan_urdu_crnn.py --line outputs/utrnet_line_crops/current_1.png --threads 2"
