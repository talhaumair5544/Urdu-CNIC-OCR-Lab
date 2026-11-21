# Offline Geo-Aware OCR Phase 2 — UTRNet image lines + mobile SQLite

**Independent repository only:** `talhaumair5544/Urdu-CNIC-OCR-Lab`.
The Windows `SecureEntry-Control-System` repository and its application,
client/server EXEs and PostgreSQL databases remain unchanged.

## Summary

Phase 1: Five user-supplied text reference tables were loaded into an OFFLINE
SQLite database under `outputs/geo/pakistan_geo.sqlite3` on Android Termux.

Phase 2: `geo_utrnet_offline.py` runs UTRNet-Small inference on locally
stored Urdu CNIC back-side LINE CROPS, passes each raw text result straight
to `geo_scan.scan_ocr_text`, and looks up spelling alternatives in SQLite.
No copy/paste of private text is required.

The scanner checks recognized (or misread) `ضلع`, `تحصیل`,
`ڈاک خانہ`, `چک نمبر` and Chak suffixes. All proposed spellings are
*review only*, because the supplied geographic reference is not certified
NADRA data and OCR recognition can misread Urdu text.

## Termux commands

Pull public CODE, then test only the geo modules:

```bash
cd ~/Urdu-CNIC-OCR-Lab && git pull --ff-only && python -m unittest discover -s tests -p 'test_geo*.py' -v
```

Then start **FAST Small-only offline** on the same four PRIVATE crops:

```bash
python geo_utrnet_offline.py \
  --line outputs/utrnet_line_crops/current_1.png \
  --line outputs/utrnet_line_crops/current_2.png \
  --line outputs/utrnet_line_crops/permanent_1.png \
  --line outputs/utrnet_line_crops/permanent_2.png \
  --img-width 320 --threads 2 --show-text
```

- `--show-text` intentionally prints PRIVATE OCR strings and geo suggestions
  only in the LOCAL terminal; redact before sending screenshots.
- Omit `--show-text` to show lengths, timing, kinds and candidate counts only.
- The default FAST path uses the author's model weights with one deterministic
  pass rather than their official multi-pass dropout ensemble; this
  can reduce or alter accuracy.
- No additional downloads after code is pulled and weights already installed.
- Weights and image crops remain under ignored `models/` and `outputs/`.
- `geo_sqlite.py init` is NOT needed again if the database already exists.

### Optional slower independent comparison

If the official Large model is already installed, use `--with-large`:

```bash
python geo_utrnet_offline.py \
  --line outputs/utrnet_line_crops/permanent_2.png \
  --img-width 320 --threads 2 --with-large --show-text
```

It loads Small, releases Small, then loads Large only for risky OCR lines,
including numeric fields. `--large-all` alongside `--with-large`
checks every selected crop. A matching Small/Large output is NOT ground truth,
and an OCR number like `114` MUST NOT be overwritten with `174` using
regional example data: only the original image can establish the digits.

## Post-review manual approval

```bash
python geo_review.py
```

Select current or permanent; enter observed fields and choose an optional
geographic spelling candidate. Type `YES` per field ONLY if checked against
the original image. Nothing is saved by default. `--save` optionally
allows an explicit final `SAVE` into device-only ignored storage, never
auto-populates the production address.

## Data provenance & limits

- Database rows: 164 districts, 678 tehsils, 136 historical prefix3 records,
  48 Chak suffix rows / 51 aliases, 113 localities, 98 post-office lists
  / 662 individual office entries, eight first-digit region labels.
- The counts represent **user-supplied unverified** records, NOT a
  certified 2026 administrative master register.
- CNIC first digit, three/five-digit registration prefixes are **never**
  treated as present/permanent residence information.
- No OCR-only system promises 100% word or digit recognition.
- Model UTRNet code and weights are noncommercial research licensed. Do
  not integrate into commercially deployed SecureEntry without permission.
- Phase 2 is command-line-only for local OCR line crops. It does NOT yet
  provide a live camera capture UI, image-side highlight review, or
  end-to-end automatic person-record form save.
