# Urdu OCR repetition loop — 2x enlargement rejected, 1x anti-repeat experiment

## Confirmed user result from Windows, 22 November 2026

| Input | Original 1x | Enhanced 2x |
| --- | --- | --- |
| Source resolution | 488x49 | 488x49 |
| Image sent to local model | 488x49 | 976x98 |
| Ollama Qwen3-VL 2B CPU-only | 48.51 seconds | 60.77 seconds |
| Generated OCR characters | 43 | 200 |
| Accuracy | Unverified; possible spelling mistakes | NOT RELIABLE: repeated phrase many times |

Neither transcription has been checked against the original printed address
letter by letter. The model's absence of question-mark uncertainty markers
is NOT verification. **Do not copy either text to the production database.**

## Fix in the OCR Lab

Updated `ollama_cpu_single_crop.py`:

- A deterministic **repetition guard** detects sequentially repeated
  multi-word phrases in the OCR hypothesis. Such output is reported as
  `SINGLE_CROP_UNRELIABLE: REPETITION_LOOP`, not `SINGLE_CROP_OK`.
- The guard **rejects and hides** repeated text even if
  `--show-text` was requested.
- Optional `--anti-repeat` experiment adds a strict nonrepetition
  Urdu transcription instruction, `repeat_penalty=1.18`,
  `repeat_last_n=64`, and reduces Urdu generation cap from 160
  to 96 tokens. This is **not an accuracy guarantee** and may truncate
  long lines. It changes settings for this request only.
- Default `--upscale 1` sends the ORIGINAL validated crop unchanged.
  The earlier 2x upscale is still available as an experiment,
  but this specific 2x case produced worse output and slower inference.
- CPU-only `num_gpu=0`, loopback-only HTTP, no image uploads to
  cloud, no model downloads, no OCR file/database writes.
- New synthetic tests cover the repetition guard, valid Urdu lines,
  optional settings, privacy and exact one-crop behavior.

## Recommended next CMD command: one original Urdu line, optional anti-repeat

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && git pull --ff-only && .venv\Scripts\python.exe -m unittest discover -s tests -p "test_ollama_cpu_single_crop.py" -v && .venv\Scripts\python.exe ollama_cpu_single_crop.py --field current_1 --model qwen3-vl:2b-instruct --upscale 1 --anti-repeat --timeout 240 --show-text
```

This runs **22 designed synthetic unit tests** followed by ONE selected
current-address first line. Tests must be confirmed on Windows;
GitHub file updates alone do not establish the model result.

If this OCR is still inaccurate, **stop tuning prompts** and review
the operator-selected original image crop boundaries, then compare
a dedicated Urdu OCR recognizer. Missing/cut off words cannot be
reconstructed by interpolation or a repetition penalty.

Do not paste unredacted private Urdu addresses, personal names or CNIC
numbers in public comments/chat. Share only success/failure, timing,
repetition flag and your own comparison judgment.

Production project `C:\FastEntrySystem` remains untouched.
