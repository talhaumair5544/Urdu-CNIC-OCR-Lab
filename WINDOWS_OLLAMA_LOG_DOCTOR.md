# Ollama Qwen3-VL: text works but image-minimal returns HTTP 500

## Windows results already confirmed

The user ran the staged diagnostic on Windows using local Ollama
v0.40.16 with installed `qwen3-vl:2b-instruct`.

```text
12/12 synthetic unit tests PASS
START: text-minimal
  SUCCESS: 7.5s; response_chars=3
START: image-minimal
  FAILED: HTTP 500; elapsed=6.29s
  class=UNCLASSIFIED_LOCAL_RUNTIME_ERROR
  clues=NONE
  fingerprint=098c900297a5
STOPPED: no private CNIC OCR tried
```

**Conclusion:** CPU/GPU Ollama text generation succeeds with the same
installed Qwen3-VL 2B tag, but the local server fails on even a tiny
synthetic PNG image using a minimal API request. This points to the
**vision/image inference path**, not the Urdu prompt, printed labels,
image crop choices, or Python OCR settings.

**This does not prove** a GPU failure, a broken model download, a
vision-encoder bug or an out-of-memory condition. HTTP 500 and an
unclassified error are insufficient for that conclusion.

## NEXT: read ONLY local Ollama server logs, with privacy protection

Run this exact ONE Windows CMD command:

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && git pull --ff-only && .venv\Scripts\python.exe -m unittest discover -s tests -p "test_ollama_windows_log_doctor.py" -v && .venv\Scripts\python.exe ollama_windows_log_doctor.py --recent-hours 24
```

The new tool:
- Locates Windows Ollama server log directory from `%LOCALAPPDATA%`
  and the uninstall-registry InstallLocation (important because this
  Ollama install was in a different Windows user profile from CMD).
- Reads ONLY `server.log`, `server-1.log` and similar rotated server
  log files. Each file read is bounded to its most recent ~2 MB.
- Selects relevant warnings/errors within the last 24 hours, when
  timestamps are present.
- Reports categories such as OUT_OF_MEMORY, VISION_ENCODER,
  RUNNER_EXIT, GPU_DRIVER, MODEL_LOAD, IMAGE_FORMAT, MODEL_FORMAT,
  REQUEST_OPTIONS and FILE_ACCESS, with counts, timestamps and short
  SHA-256 fingerprints.
- NEVER echoes raw server.log lines, file paths, private identity
  images, prompts, raw CNIC text or actual log error strings.
- Does not start, stop, reinstall, update, download, or change Ollama
  or SecureEntry. No network requests or model inference.

**Important:** Do not paste the raw `server.log` into GitHub or
public chat: server logs can contain private paths and prompts.
Only the sanitized console output of this script is suitable for
sharing here.

## Official documentation

Ollama recommends inspecting Windows server logs at
`%LOCALAPPDATA%\Ollama\server.log` and rotated `server-#.log`:
https://github.com/ollama/ollama/blob/main/docs/troubleshooting.mdx

A historical Windows Qwen3-VL issue also reported HTTP 500 with
**256k-context** configurations. The user's minimal image probe sent
no explicit context override, so that is only a comparison—not a
diagnosis or reason to change global settings blindly:
https://github.com/ollama/ollama/issues/12998

If logs show a GPU/backend error, a controlled CPU-only or different
vision model test may help, but only *after* corroborating the
reported signal. Do not install larger models, alter production
software, or call private OCR again until synthetic images run.

Existing `C:\FastEntrySystem` production project is untouched.
