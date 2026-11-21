#!/data/data/com.termux/files/usr/bin/bash
# No CNIC upload; author UTRNet source code fetched separately into ignored models/.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
echo "Setting up research-only UTRNet-Large, without changing SecureEntry."
if ! command -v pkg >/dev/null 2>&1; then
  echo "This script is for Android Termux; see UTRNET_LARGE_SETUP.md for PC setup." >&2
  exit 2
fi
pkg install -y git python python-numpy python-pillow python-torch
python -c 'import torch, numpy, PIL; print("Torch:",torch.__version__,"NumPy:",numpy.__version__,"Pillow:",PIL.__version__)' || {
  echo "PyTorch runtime did not load. Do not download weights yet; send the full error (no CNIC data)." >&2
  exit 2
}
DEST="$ROOT/models/upstream/UTRNet"
if [ ! -f "$DEST/model.py" ]; then
  mkdir -p "$(dirname "$DEST")"
  git clone --depth 1 https://github.com/abdur75648/UTRNet-High-Resolution-Urdu-Text-Recognition.git "$DEST"
fi
if [ ! -f "$DEST/UrduGlyphs.txt" ]; then
  echo "Official source missing UrduGlyphs.txt" >&2
  exit 2
fi
mkdir -p "$ROOT/models/utrnet-large"
echo "Source and ML runtime available; next obtain official Large weights from authors' Google Drive."
echo "See UTRNET_LARGE_SETUP.md. Do not use the unrelated UNet demo checkpoint as Large."
