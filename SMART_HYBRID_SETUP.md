# Smart hybrid UTRNet review (experimental, Android Termux)

This is a **research-only** offline tool for a user-provided, private CNIC
line crop. No data leave the device, and the script never edits address fields.

## Why this pipeline exists

Measured on one phone and one CNIC back-side sample:
- UTRNet-Large / HRNet / width 320: about 22 seconds per line.
- UTRNet-Small / UNet / width 320: about 2.3 seconds per line.
- Small has shown wrong district letters and a numeric discrepancy on this
  sample, despite completing all four lines in about 9 seconds.
- Therefore, Small can be a useful **primary candidate**, but do not
  accept its digits or address automatically.

## Approach

1. Keep four vetted Urdu line crops only in ignored `outputs/`.
2. Load Small once and OCR every line using one deterministic, experimental
   DBiLSTM pass; preserve every raw string.
3. Escalate a line to Large if it contains visible digits, an empty OCR
   result, a suspect `تحصیل` label, or a district name following `ضلع`
   that is missing from the user-supplied reference table.
4. Release Small and load Large once (to reduce memory pressure) for the
   flagged lines. `--large-all` tests every line; `--no-large` runs triage only.
5. Compare outputs. If digits differ, **do not resolve by majority vote,
   matching another address line, CNIC registration area, or assumed
   address**. Require a human to check the original image.
6. Prefix5 is a **historical registration hint only**, not a claim about
   actual current/permanent address. Reference suggestions need review.
7. No images, OCR output or private fields are stored, saved or uploaded
   by this script. `--show-text` prints private OCR only on the phone.

## Termux command — same four line images

```bash
cd ~/Urdu-CNIC-OCR-Lab && git pull --ff-only && python -m unittest discover -s tests -v
python smart_hybrid_utrnet.py \
  --line outputs/utrnet_line_crops/current_1.png \
  --line outputs/utrnet_line_crops/current_2.png \
  --line outputs/utrnet_line_crops/permanent_1.png \
  --line outputs/utrnet_line_crops/permanent_2.png \
  --img-width 320 --threads 2 --prefix5 31102
```

No `--show-text` in the default command: it displays character counts,
durations, review reasons and model agreement only, not a private address.
For local human review, optionally add `--show-text`, but redact before
sharing screenshots.

## Limitations

- The current escalation policy is only a **heuristic**; a wrong Small
  reading can still look valid and escape fallback.
- Large is also fallible; disagreement is not proof either one is correct.
- The official model's five stochastic dropout passes are replaced by one
  deterministic pass in fast mode, changing its mathematical behavior.
- This lab has not validated population-scale accuracy, CER, recall of
  critical fields, or production-level speed; use a varied authorized
  evaluation set before deployment.
- Author's UTRNet code and weights are under noncommercial research licence;
  **do not integrate this in SecureEntry production without permission**.
