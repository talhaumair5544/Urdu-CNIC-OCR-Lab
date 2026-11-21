#!/data/data/com.termux/files/usr/bin/bash
# Public Indra OCR RTL model only; NEVER upload local CNIC images or OCR text.
# Weights carry MODIFIED OpenRAIL-M restrictions (not Apache-2.0).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if ! command -v pkg >/dev/null 2>&1; then
  echo "ERROR: Use Android Termux for this installation." >&2
  exit 2
fi
pkg install -y python-onnxruntime python-numpy python-pillow curl
MODEL_DIR="$ROOT/models/indra-rtl"
mkdir -p "$MODEL_DIR"
BASE_URL="https://huggingface.co/datalab-to/indra-ocr/resolve/v1.1.0"
for name in rec_rtl.onnx meta.json LICENSE; do
  file="$MODEL_DIR/$name"
  if [ ! -s "$file" ]; then
    echo "Downloading PUBLIC Indra RTL model support file: $name"
    curl --fail --location --retry 3 --connect-timeout 25 \
      "$BASE_URL/$name" -o "$file.part"
    mv "$file.part" "$file"
  fi
done
python - <<'PY'
from pathlib import Path
import onnxruntime as ort
from indra_urdu_onnx import load_rtl_characters
p = Path('models/indra-rtl')
model = p/'rec_rtl.onnx'
if model.stat().st_size < 500000:
    raise SystemExit('Indra RTL model too small; check download')
chars = load_rtl_characters(p/'meta.json')
options = ort.SessionOptions()
options.intra_op_num_threads = 2
session = ort.InferenceSession(str(model), sess_options=options, providers=['CPUExecutionProvider'])
ins = {x.name:x.shape for x in session.get_inputs()}
outs = [x.name for x in session.get_outputs()]
if not {'x','widths'} <= set(ins) or not {'ids','conf','lengths'} <= set(outs):
    raise SystemExit(f'Unexpected ONNX contract: inputs={ins}; outputs={outs}')
print('INDRA RTL ready:', model.stat().st_size, 'bytes;',len(chars),'RTL tokens')
print('Model inputs:',ins)
print('Model outputs:',outs)
PY
echo "NOTE: weights are modified OpenRAIL-M; research-only benchmark; production requires licence review."
echo "READY: python indra_urdu_onnx.py --line outputs/utrnet_line_crops/current_1.png --threads 2"
