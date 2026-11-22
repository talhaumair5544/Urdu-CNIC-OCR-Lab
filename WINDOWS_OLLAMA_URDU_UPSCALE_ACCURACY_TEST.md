# Urdu Current Address accuracy: Qwen3-VL CPU-only, original vs 2x crop

## Latest user-verified Windows run

- Model: `qwen3-vl:2b-instruct`, CPU-only `num_gpu=0`
- Role: `current_1` (first of FOUR Urdu-address text line crops)
- `SINGLE_CROP_OK` with `response_chars=43`
- Processing: **48.51 seconds**, above 15-second target
- `Urdu script detected: True`
- `Uncertain characters flagged: False`
- OCR hypothesis contained suspicious spellings/possibly incomplete
  words; no original-image verification has been provided.
- **No conclusion that the extracted current address is correct.**
  Neither Urdu-script detection nor absence of question marks
  establishes accuracy.

## Controlled accuracy comparison: in-memory image enhancement only

The OCR Lab now supports `--upscale 2` in the EXISTING
`ollama_cpu_single_crop.py`. This:
- Uses the **same latest validated** current-address first-line crop,
  not an entire photo, identity digits, or other address.
- Opens that crop only. In-memory image is scaled 2x using Lanczos
  and mild contrast 1.15. Nothing is written to disk.
- Preserves all original source image files unchanged.
- Uses the already-successful LOCAL Ollama CPU settings
  (`num_gpu:0`) without cloud access or model downloads.
- Uses the **same literal Urdu transcription prompt** and
  maximum tokens as previous experiment. Only image prep changes.
- Does not infer/correct words, place names, district, or Chak numbers.
- Prints pixel dimensions to distinguish original vs enhanced runs.
- Shows private OCR text only when `--show-text` is explicit;
  never automatically saves/approves any reading.

### ONE Windows CMD command

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && git pull --ff-only && .venv\Scripts\python.exe -m unittest discover -s tests -p "test_ollama_cpu_single_crop.py" -v && .venv\Scripts\python.exe ollama_cpu_single_crop.py --field current_1 --model qwen3-vl:2b-instruct --upscale 2 --timeout 240 --show-text
```

This runs 17 designed synthetic tests then **ONE** actual private
current_1 crop. The command shows the output **locally**, not in ChatGPT.
Avoid pasting personal address verbatim. To share performance findings,
send only `SINGLE_CROP_OK`, `elapsed`, `IMAGE_MODE` and your
human judgment of correctness.

**Comparison:** previous original run was 48.51s. If upscaled OCR
is worse or too slow, keep `--upscale 1` (the default). Upscaling
cannot reconstruct missing strokes or words cropped out of the image.

**Important:** If the line ends in a clipped/partial word, re-check
the six-box back-crop GUI selection. A too-tight crop cannot be fixed
by prompting or interpolation. The current-address first line must
not accidentally include the second line or permanent address.

Production `C:\FastEntrySystem` and database are untouched.
