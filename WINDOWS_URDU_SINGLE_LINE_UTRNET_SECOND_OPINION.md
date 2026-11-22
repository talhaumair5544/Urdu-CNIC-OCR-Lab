# Urdu CNIC OCR: Qwen3-VL vs offline UTRNet-Small on EXACTLY one text-line crop

## Observation from user's latest Windows run

The local Qwen3-VL 2B `current_1` first Urdu line (488x49 original pixels)
ran CPU-only with the experimental `--anti-repeat` option.
- **22/22** synthetic tests PASS
- `SINGLE_CROP_OK`, 51.78 seconds, 45 generated characters
- Urdu-script detected, no repetition-loop warning
- Spelling still suspicious. Actual characters have **not** been verified
  by comparison with printed image, so address is NOT approved.
- Previous original 1x Qwen: 48.51 seconds; 2x Lanczos Qwen:
  60.77 seconds with repeated phrases / hallucinated text.

## Why not keep tuning the Qwen prompt?

One single-line OCR takes 48–61 seconds, much slower than the
15-second target, and two differently tuned Qwen outputs disagree.
A generative vision model can hallucinate plausible locality names.
Neither the absence of `?` nor Urdu-script detection is an accuracy
score.

The repository already contains offline **UTRNet-Small**, a
dedicated non-generative Urdu text-line recognizer. We should compare
a second model on the **same operator-approved line**. The model's
author-supplied code and weights carry research/noncommercial
restrictions: use in this isolated private lab only, not the
SecureEntry production application without rights/permission.

## One Windows CMD command (private, read-only comparison)

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && git pull --ff-only && .venv\Scripts\python.exe -m unittest discover -s tests -p "test_urdu_one_line_second_opinion.py" -v && .venv\Scripts\python.exe urdu_one_line_second_opinion.py --field current_1 --mode official --width 400 --threads 4 --preview --show-text
```

This runs 10 designed synthetic tests (Windows results pending) then
selects only the latest **validated** `current_1` back-address crop.
It checks that the locally installed original UTRNet code and
UTRNet-Small trained weights exist. No new downloads.

A local GUI displays:
- The exact original pixels at 1x
- The same crop at 3x **nearest-neighbor zoom** (more visible pixels,
  *no new detail*) with horizontal scrolling
- The leftmost/rightmost printed letters and possible cropped edges

**Inspect the crop for all characters and incomplete words.**
Close the GUI window using the provided button, then offline UTRNet
loads and reads ONLY this one crop.

Terminal output:
- `MODEL_LOAD_SECONDS` (separate cold-start overhead)
- `INFERENCE_SECONDS` (model forward on one line)
- `CHARACTERS`
- `OCR TEXT` private text only when `--show-text` is explicit

This is a SECOND OCR HYPOTHESIS, not a correction. The lab never
writes back results to source photos, the SQLite geo dataset,
or the SecureEntry database. It does not contact the internet,
Ollama, or an OCR cloud API.

If model files are missing, it fails safely and reports only the
error class. See `UTRNET_SMALL_SETUP.md`, but avoid fetching a
new model until we know the local model is missing.

## Interpreting the comparison

- **If printed crop is cut off:** re-crop the complete line in the
  six-box GUI before OCR. No model can recover absent letters.
- **If UTRNet is much faster but misspells:** speed is solved, accuracy
  is not. Do not silently substitute district/tehsil/Chak names.
- **If both readers differ:** neither is a tie-breaker; operator
  visually confirms every printed word and digit.
- **If independent OCR matches the image:** record validation
  separately; still don't assume results transfer to other CNICs.

Privacy: Avoid pasting unredacted private Urdu address, full name,
ID number, local path, or images into chat or GitHub issues.
You can share only command status, timing, character count,
and whether the crop/recognition matched the original.

Production `C:\FastEntrySystem` is untouched.
