# Qwen3-VL 2B Windows: controlled CPU-only vision diagnostic

## Confirmed on this workstation (November 22, 2026)

- `ollama.exe` version `0.40.16` located via Windows registry
- Local API `http://127.0.0.1:11434` operational
- `qwen3-vl:2b-instruct` already installed
- **22/22 Windows log doctor synthetic tests passed**
- Ollama local `server.log`: **16 dated GIN POST /api/chat requests returned HTTP 500**
- Qwen3-VL **text-only** test succeeded (~7.5 seconds)
- Tiny **synthetic image** minimal vision test returned HTTP 500 (~6.29 seconds)
- Server log only recorded HTTP access failures and did not expose
  a trustworthy CUDA/VRAM/memory/vision root cause

**Do not infer that the hardware is faulty solely from HTTP 500.**
No CNIC/Urdu address OCR results have been produced by Ollama yet.

## Why test CPU-only?

A November 3, 2026 issue report for **different** Qwen2.5-VL 3B on
Windows 11 + NVIDIA GPU described the same pattern: text-only worked,
vision requests returned 500, and **per-request `num_gpu: 0` CPU
execution worked**, avoiding a GPU image-encoder path.

Reference:
https://github.com/ollama/ollama/issues/19482

This is an *analogy*, NOT proof of the cause for Qwen3-VL 2B on this
specific Windows system.

Ollama official API supports:
- `POST /api/show` and `capabilities: ['completion','vision']`
- `POST /api/chat` with image base64 and request-specific `options`
- `options.num_gpu`, including zero, for model runtime configuration

Official docs:
https://github.com/ollama/ollama/blob/main/docs/api.md

## Next exact Windows CMD command

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && git pull --ff-only && .venv\Scripts\python.exe -m unittest discover -s tests -p "test_ollama_cpu_vision_probe.py" -v && .venv\Scripts\python.exe ollama_cpu_vision_probe.py --model qwen3-vl:2b-instruct --timeout 150
```

The program will:
1. Check installed local model and reported `vision` capability from
   `POST /api/show` (the full model information, Modelfile and paths are
   NEVER printed).
2. Generate an artificial 420x100 PNG reading **TEST 123** entirely in
   RAM (no file written), not any real ID photo.
3. Send ONE `POST /api/chat` request to loopback only, with
   `options: {num_gpu:0, num_predict:32, temperature:0}`.
4. Report CPU-only vision success/failure, wall-clock runtime and
   15-second speed goal; or HTTP status + whitelisted error
   category/signals without any raw server logs or private paths.
5. Do NOT change the Windows Ollama global config, install/reinstall
   programs, download weights, delete models, reboot, open personal
   CNIC crops, or touch `C:\FastEntrySystem`.

If CPU vision **works**, the next test should be limited to one private
front crop or one Urdu back line, with human visual verification; CPU
speed could exceed 15 seconds per crop. Only after the first field works
should the pipeline expand to both full Urdu addresses.

If CPU vision **also fails**, do not keep repeating all seven CNIC
requests. Instead compare the safe error category, run GPU diagnostic
only if justified, or evaluate an alternate local vision model/backend.
No OCR output is trusted/auto-approved.
