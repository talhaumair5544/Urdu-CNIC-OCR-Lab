# Qwen3-VL CPU-ONLY: first real CNIC field (ONE crop at a time)

## Latest Windows result — success on a generated image

- Ollama v0.40.16 installed; model `qwen3-vl:2b-instruct`.
- 12/12 controlled CPU probe synthetic tests PASS (confirmed on user's PC).
- Local model `/api/show` reports **vision capability=True**.
- CPU-only synthetic TEST 123 recognized successfully:
  `CPU_VISION_OK: elapsed=43.49s; response_chars=7; 15s_target=EXCEEDED`
- Earlier automatic minimal vision request returned HTTP 500.
- This demonstrates **CPU-only synthetic vision works**, NOT that English
  CNIC text or four Urdu address lines have been read correctly.
- It does not prove that GPU hardware is defective, nor meet the 15s goal.
  The 43.49s may include model startup and inference overhead.

## Next: one English front crop only

Run this single command in Windows CMD:

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && git pull --ff-only && .venv\Scripts\python.exe -m unittest discover -s tests -p "test_ollama_cpu_single_crop.py" -v && .venv\Scripts\python.exe ollama_cpu_single_crop.py --field name --model qwen3-vl:2b-instruct --timeout 150
```

The scanner chooses the **latest validated front three-box session**,
validates its manifest, and sends **only the selected `name` crop**
for Ollama inference. The validation may inspect metadata of other
front crops, but none of those other image bytes are sent to the model.
The request
uses the same CPU-only approach as the successful synthetic probe:
- Local Ollama `http://127.0.0.1:11434/api/chat` only, proxy disabled.
- `options.num_gpu=0` applies **to this request only**.
- No `think`, `num_ctx` or `top_k` settings.
- Maximum 80 generated tokens for the English front field.
- No retry, no download, no image export, no database write.
- Outputs model elapsed seconds and the number of characters returned.
- **Private OCR text is hidden by default.**

To see the actual name OCR **only on your own PC**, rerun with
`--show-text`. This can reveal real full names/addresses in CMD;
do NOT paste unredacted text or screenshots into public chat.
For `--field cnic`, numeric ID digits are always masked even with
`--show-text`.

Field selector options for subsequent testing:
`name`, `father`, `cnic`, `current_1`, `current_2`,
`permanent_1`, `permanent_2`.
The four Urdu address lines are kept independent.
**Do NOT run all seven OCR fields yet**, as CPU inference may be slow.

If `SINGLE_CROP_OK` appears, local CPU image processing succeeded;
it does NOT prove any printed English or Urdu character is correct.
A human must compare OCR to the original printed crop before saving
any identity or address detail. `SINGLE_CROP_FAILED` and
`SINGLE_CROP_EMPTY` fail without saving a record.
If first real field works, test ONE Urdu back line next, then investigate
performance improvements without sacrificing accuracy or privacy.

Production project `C:\FastEntrySystem` and its database remain untouched.
