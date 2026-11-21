#!/data/data/com.termux/files/usr/bin/bash
# Offline OCR inference after downloading PUBLIC model only. No CNIC uploads.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if ! command -v pkg >/dev/null 2>&1; then
  echo "ERROR: this installer is for Android Termux only." >&2
  exit 2
fi
pkg install -y python-onnxruntime python-numpy python-pillow curl
python -c 'import onnxruntime, numpy, PIL; print("ONNX Runtime ready:", onnxruntime.__version__)'
mkdir -p models/ppocrv5-urdu
MODEL="$ROOT/models/ppocrv5-urdu/inference.onnx"
URL="https://huggingface.co/PaddlePaddle/arabic_PP-OCRv5_mobile_rec_onnx/resolve/main/inference.onnx"
if [ ! -s "$MODEL" ] || [ "$(wc -c < "$MODEL")" -lt 1000000 ]; then
  echo "Downloading public official PaddleOCR Urdu-capable ONNX model (~8 MB)."
  curl --fail --location --retry 3 --connect-timeout 25 "$URL" -o "$MODEL.part"
  mv "$MODEL.part" "$MODEL"
fi
python -c 'from pathlib import Path; import onnxruntime as ort; p=Path("models/ppocrv5-urdu/inference.onnx"); s=ort.InferenceSession(str(p),providers=["CPUExecutionProvider"]); print("Official PaddleOCR ONNX validated:", p.stat().st_size, "bytes; input:",s.get_inputs()[0].shape,"output:",s.get_outputs()[0].shape)'
echo "READY. Run: python ppocrv5_urdu_onnx.py --line outputs/utrnet_line_crops/current_1.png"
echo "All CNIC image processing stays on phone; no files uploaded."
