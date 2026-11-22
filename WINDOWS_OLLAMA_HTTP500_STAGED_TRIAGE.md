# Ollama Qwen3-VL 2B: HTTP 500 even with artificial TEST 123 image

## Verified Windows observations

- Ollama Windows **0.40.16** executable and local service are operational.
- The installed public local model tag is **qwen3-vl:2b-instruct**.
- Existing 7 CNIC crop requests returned **7/7 RuntimeError**; no OCR.
- A synthetic TEST 123 image request returned **HTTP 500**,
  with `UNCLASSIFIED_LOCAL_RUNTIME_ERROR` in the old diagnostic.
- The 10 earlier synthetic unit tests are **10/10 PASS**, so the
  failure is server-side runtime behavior, not the unit test framework.
- The HTTP 500 itself is not sufficient evidence to attribute the
  failure to RAM, GPU, model format, image payload, or an optional setting.

## One-command staged, synthetic-only diagnosis

In Windows CMD:

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && git pull --ff-only && .venv\Scripts\python.exe -m unittest discover -s tests -p "test_ollama_vision_failure_triage.py" -v && .venv\Scripts\python.exe ollama_vision_failure_triage.py --model qwen3-vl:2b-instruct --timeout 60
```

This does NOT open any CNIC image or Urdu address. No more public model
downloads, no EXE build, no production database changes.

The script uses THREE progressive local-only artificial tests, stopping
at the first failure:

1. `text-minimal`: short text-only `/api/chat` request (no image,
   no extra tuning options). If this fails, investigate **model loading,
   runner process, memory or server log** before any OCR.
2. `image-minimal`: artificial TEST 123 PNG with minimal supported
   `/api/chat` parameters. If text-only works and this fails,
   investigate **vision encoder/image handling**.
3. `image-original-options`: identical artificial image with the
   existing OCR Lab `think: false`, `num_ctx:2048`, and short
   generation settings. If step 2 works but this fails, the problem
   may be **request option incompatibility**, not model weights.

Each failed request prints:
- The stage and elapsed seconds;
- HTTP status or timeout kind;
- A **whitelisted technical classification** such as
  `INSUFFICIENT_RAM_OR_VRAM`, `MODEL_RUNNER_EXITED`,
  `MODEL_LOAD_FAILURE`, or `VISION_ENCODER_ERROR`;
- Sanitized coarse clues (MEMORY_ALLOCATION, GPU_BACKEND,
  MODEL_LOAD, VISION_ENCODER, REQUEST_OPTION, etc.);
- A 12-character SHA256 fingerprint to compare error consistency.

The tool does not echo raw server errors, arbitrary local paths,
prompts, model payloads, image data or user identifiers.

**Important:** `HTTP 500` alone does not mean your computer lacks RAM.
Do not remove models, reinstall Ollama, reset Windows, disable antivirus
or change the SecureEntry production project based on the status alone.

## If synthetic text-only fails

Ollama's official Windows troubleshooting guide states server log
locations typically include:

```text
%LOCALAPPDATA%\Ollama\server.log
%LOCALAPPDATA%\Ollama\server-#.log
```

View logs LOCALLY in File Explorer, but do not paste unredacted logs
into GitHub or chat. They may contain user paths, prompts, local
identifiers or other sensitive data.

Official docs:
https://github.com/ollama/ollama/blob/main/docs/troubleshooting.mdx

A safe follow-up should diagnose using the categories before trying
changes to model startup configuration. CPU-only fallback may be
appropriate if logs prove a GPU issue, but it should not be forced
blindly or affect the user's live software setup.

Once all synthetic stages pass, only then test ONE private front field
before rerunning full Urdu/English 7-field OCR. Even a successful model
output requires image-grounded human verification of each character
and every digit.
