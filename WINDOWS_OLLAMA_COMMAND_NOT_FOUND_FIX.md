# Fix Windows: 'ollama' not recognized — auto-detect executable

The user already ran **17/17 successful synthetic vision OCR tests**.
The chain then stopped at:

```text
'ollama' is not recognized as an internal or external command,
operable program or batch file.
```

**This means the Windows CMD cannot resolve `ollama.exe`; it does not
indicate a failure of the CNIC OCR test. The 7 real Ollama image
inferences have NOT run yet.** Windows Ollama may be installed but not
present on PATH (e.g. older CMD launched before installation), or the
application may be absent.

Official Windows Ollama installation is usually:

```text
%LOCALAPPDATA%\Programs\Ollama\ollama.exe
```

Official documentation:
https://docs.ollama.com/windows
Official Windows download:
https://ollama.com/download/windows

## One Windows CMD command (automatic detection + safe local run)

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && git pull --ff-only && powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\run-ollama-vision-windows.ps1 -Model qwen3-vl:2b-instruct -Scope all -ShowText
```

What this launcher does:
1. Locates `ollama.exe` under the official per-user install path,
   possible alternate install locations, and current PATH.
2. If it is **not installed or cannot be found**, prints the OFFICIAL
   Windows download URL and stops. **Does not install silently**.
3. Forces `OLLAMA_HOST=127.0.0.1:11434` for the current launcher
   process and checks local API, with HTTP proxy disabled.
4. If the local server is stopped, launches `ollama serve` in a new
   local process. Never starts a cloud endpoint.
5. Lists already-installed local model tags. If the requested public
   `qwen3-vl:2b-instruct` model exists, it SKIPS downloading.
6. If absent, runs the official `ollama pull` for the PUBLIC model
   weights only. User has previously requested this model explicitly.
7. Runs the OCR lab's `--doctor`, then **3 English FRONT fields and
   4 Urdu BACK text lines** from the user's already-saved private crops.
8. Reports 15-second/per-crop target vs actual elapsed wall time. Real
   execution can be significantly slower, especially on a CPU.
9. No photo is sent to a public server. Private images are passed
   exclusively to the loopback Ollama API, and OCR results never get
   auto-approved or written to SecureEntry.

**If Ollama is absent:** manually install from
https://ollama.com/download/windows,
launch Ollama once from Windows Start Menu and rerun the same command.

**If Ollama is installed somewhere else:** the launcher checks current
PATH too. Open a new CMD after Ollama installation.

## Privacy

The `-ShowText` argument deliberately prints names and Urdu addresses
in the LOCAL PC terminal for manual checking; the 13-digit CNIC
number always prints with digits masked. **Redact personal names,
addresses and numbers before sharing logs.**

The separate EasyOCR second-engine log is also successful as a
software/install test (12/12 synthetic tests; public model ready).
EasyOCR recognized the leading English name more accurately than
PaddleOCR, but its Father Name remained partly wrong and its identity
number was not syntax-valid (0/2). None of those outputs has been
verified against a private original card image.

This GitHub-only change touches no SecureEntry production files, and
does not compile any EXE.
