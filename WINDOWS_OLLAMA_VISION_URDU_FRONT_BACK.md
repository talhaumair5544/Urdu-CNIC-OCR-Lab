# OFFLINE Ollama Vision: CNIC front + Urdu back address — Windows Lab

## What the user needs

One vision model to read ALL **7 operator-reviewed text crops**:

| # | Saved crop | What the model reads |
|---|---|---|
| 1 | Latest front precision `01_name.png` | English NAME |
| 2 | Latest front precision `02_father.png` | English FATHER NAME |
| 3 | Latest front precision `03_cnic.png` | 13-digit ID Number |
| 4 | Latest six-box back `02_current_2.png` | CURRENT Urdu address, line 1 |
| 5 | Latest six-box back `03_current_3.png` | CURRENT Urdu address, line 2 including Chak |
| 6 | Latest six-box back `05_permanent_2.png` | PERMANENT Urdu address, line 1 |
| 7 | Latest six-box back `06_permanent_3.png` | PERMANENT Urdu address, line 2 including Chak |

The two other back-side boxes **#1 and #4** are printed section labels,
not address text lines, so they are excluded from transcription.

Earlier OCR Lab evidence:
- UTRNet-Small official read 4 Urdu address text lines in about 532ms
  CPU inference, but had some digit/spelling mistakes.
- English PaddleOCR v5 runs individual front crops around 9–13ms, but
  struggles with first letters and 13-digit ID; latest precision CNIC
  still failed formatting (0/2).
- Number-only PaddleOCR + human image verification was performed locally.
- The new Ollama experiment is a **third, different vision architecture**.
  Its actual precision on Pakistani CNIC Urdu Nastaliq is NOT yet measured.

## Recommended local Ollama models — first benchmark 2B

Official Ollama models:
- **Start with `qwen3-vl:2b-instruct`**, about 1.9GB download.
- Optional `qwen3-vl:4b`, about 3.3GB download, if 2B quality is poor.
- Fallback `qwen2.5vl:3b`, about 3.2GB download.

Sources:
- https://ollama.com/library/qwen3-vl
- https://ollama.com/library/qwen3-vl:2b-instruct
- https://ollama.com/library/qwen3-vl:4b
- https://ollama.com/library/qwen2.5vl

Qwen3-VL requires Ollama >=0.12.7. Check `ollama --version` first.
A 2B parameter model is a better first **speed** benchmark on CPU/
small VRAM hardware; do not assume it is best at Nastaliq or more
accurate than the 4B. Loading vision weights and inferring at CPU speed
can take substantially more than 15 seconds; 15s PER CROP is a
measurable TARGET, not guaranteed latency, and seven crops may take
more than 105s in total. First call includes model loading overhead.
The tool prints real elapsed wall-clock time per cropped field.

## 1. Download ONLY public local vision weights

Open Windows CMD, verify Ollama is installed:
```bat
ollama --version
```

If the local Ollama service is running, download the official model once:
```bat
ollama pull qwen3-vl:2b-instruct
```

This step requires internet for **public model weights only**.
Never run `ollama pull` on a CNIC file, and never use Ollama cloud models
with private identity documents.

If Ollama service is not running, start Ollama desktop locally or launch
`ollama serve` in a separate CMD window before running the lab scan.
Do not expose local port 11434 to the LAN or internet.

## 2. One CMD to pull GitHub code, test safety, and run all 7 fields

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && git pull --ff-only && .venv\Scripts\python.exe -m unittest discover -s tests -p "test_ollama_vision_cnic_offline.py" -v && .venv\Scripts\python.exe ollama_vision_cnic_offline.py --doctor && .venv\Scripts\python.exe ollama_vision_cnic_offline.py --scope all --model qwen3-vl:2b-instruct --target-seconds 15 --timeout-seconds 90 --show-text
```

**No new Python pip package** is needed: `urllib`, `base64`, `json`,
`pathlib`, `time` are in Python standard library. Existing Lab
modules/Pillow are reused; Ollama performs the local vision inference.

In the test, all images are loaded from already-saved LOCAL `outputs/`
sessions. The full image data are sent as base64 **only to
http://127.0.0.1:11434/api/chat**, with all HTTP proxies disabled.
The program allows strictly 3 local model tags and explicitly forbids
cloud models. It will NEVER auto-download a model during inference.

`--doctor` only checks the loopback service/version/installed model tags;
it does NOT open or send any CNIC photo.

`--scope all`: English front 3 + Urdu back 4 lines. Other options:
`--scope front` and `--scope back`.

`--show-text` prints Name/Father and Urdu line OCR ONLY in the private
Windows console. CNIC digits are **masked** with X, even when the option
is enabled; the program reports shape validity but does not reveal a
complete identity number to a pasted log.

The prompts enforce **literal** transcription: Urdu script for back
addresses; no invented tehsil, district, village/Chak number, guessed
names, or copying values between current/permanent. Vision LLMs may
still hallucinate: instructions do NOT guarantee obedience or accuracy.
Every number, Urdu letter and personal name requires original-image
inspection before any save. In particular, existing Geo SQLite name
suggestions are NOT evidence that a digit in a photographed card
should be changed.

## 3. Optional stronger/heavier model, SAME installed cropping sessions

```bat
ollama pull qwen3-vl:4b
```

Then benchmark locally with:
```bat
cd /d C:\Urdu-CNIC-OCR-Lab && .venv\Scripts\python.exe ollama_vision_cnic_offline.py --scope all --model qwen3-vl:4b --target-seconds 15 --timeout-seconds 120 --show-text
```

4B needs more RAM/VRAM and often runs slower than 2B on CPU.
No reliable 15-second guarantee can be made without testing this
specific Windows PC, CPU, GPU availability, available RAM, model
quantization, and the 7 actual crop sizes.

## Technical and privacy conditions

- No new GUI/cropping needed for the 7 saved field regions.
- No HTTP calls to external domains from the test; `http://127.0.0.1:11434`
  is the sole allowed endpoint, HTTP proxies are turned off. Ensure
  Ollama itself is operating in LOCAL mode.
- No model auto-pull, cloud inference or uploaded CNIC images.
- No OCR text or image written by the Ollama script; no automatic
  identity approval, address/geography correction, client/server build
  or SecureEntry production database changes.
- Human review is required even for apparently valid 13-digit patterns.
- If public model download fails, fix Ollama installation/network
  first. The main `.venv` and UTRNet/PP-OCRv5 files are not touched.

Research-only until accuracy is measured on multiple real Pakistani
CNIC examples with labels manually verified offline.
