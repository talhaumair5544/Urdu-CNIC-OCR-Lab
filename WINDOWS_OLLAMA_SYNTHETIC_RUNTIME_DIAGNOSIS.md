# Ollama Qwen3-VL all seven CNIC crops returned RuntimeError: safe diagnosis

Windows user log confirmed:
- Ollama registered installation found: v0.40.16
- Loopback Ollama API **ready**: 127.0.0.1:11434
- `qwen3-vl:2b-instruct` already downloaded
- Exactly **7/7 OCR image requests failed**, each displayed only
  `LOCAL MODEL ERROR (RuntimeError)`
- Total elapsed for seven errors: **95.7 seconds**
- **ZERO** English front or Urdu back OCR text was returned
- No original CNIC image was uploaded or written

This proves the executable/service/model tag checks passed, but it
does NOT tell whether the runtime error is HTTP 500, a runner crash,
insufficient system RAM/VRAM, unsupported model settings, or a request
timeout. The previous code printed only exception class and obscured
its status and safe diagnostic category.

## Run ONE synthetic-image local runtime probe — no CNIC photo opened

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && git pull --ff-only && .venv\Scripts\python.exe -m unittest discover -s tests -p "test_ollama_vision_runtime_probe.py" -v && .venv\Scripts\python.exe ollama_vision_runtime_probe.py --model qwen3-vl:2b-instruct --timeout 60
```

The program constructs a 420×100 pixel `TEST 123` artificial image in
RAM, then sends **one** local request to
`http://127.0.0.1:11434/api/chat`. There are NO private images,
names, CNIC numbers, family details, Urdu addresses, or production
record files involved. The local API check uses no HTTP proxy and
refuses cloud model tags. No new weights downloaded.

Its output contains at most:
- `PROBE FINISHED: local HTTP=200; wall_time=...; response_chars=...`
- `TEST-TEXT READABILITY: ...` (no real CNIC verification)
- OR `PROBE FAILED: HTTP ... | category=MODEL_RUNNER_EXITED`
- OR `... category=INSUFFICIENT_RAM_OR_VRAM`
- OR a 60-second timeout category or an unknown local runtime error.

The probe categorizes errors from the local daemon **without printing
raw error bodies**, which can include private local paths or prompts.

If the synthetic image fails, there is no value repeating 7 CNIC OCR
calls. Inspect Ollama's **local server** memory/resource state and, if
necessary, test smaller/context-limited settings or install a
suitable model only with explicit user approval.

If synthetic vision **succeeds**, rerun the original Windows launcher
for all 7 operator-selected private OCR crops:

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\run-ollama-vision-windows.ps1 -Model qwen3-vl:2b-instruct -Scope all -ShowText
```

The 7-crop runner now STOPs after its FIRST error rather than silently
continuing and printing a misleading successful completion.
This is a research experiment only; no automatic names, numbers,
addresses, or database changes are allowed.

Production `C:\FastEntrySystem` remains untouched, no rebuilds.
