# Geo-Aware Urdu OCR Phase 3 — Mobile cross-address review and private names

Independent OCR research repository only. **NOT** SecureEntry production.

## What the completed on-phone Phase 2 benchmark established

On the user's Termux CPU, UTRNet-Small/width320/2threads read four
existing local line crops in 8.63s neural inference. 18/18 tests passed.

- Current line's Chak OCR: a numeric reading different from the permanent line
- Permanent line's Chak OCR: a conflicting numeric reading
- An Urdu district spelling had a high *reference similarity*, not OCR certainty
- A spaced post-office spelling matched the stored name after removing spaces
- One residential locality was absent from the reference gazetteer

This phase does not pretend the reference data confirm any identity or address.

## 1. Pull new code and test (internet for Git pull only)

```bash
cd ~/Urdu-CNIC-OCR-Lab && git pull --ff-only && python -m unittest discover -s tests -p 'test_geo*.py' -v
```

Expected total: 25 synthetic geo tests. No model download or production build.

## 2. Run private four-line UTRNet + SQLite review

```bash
python geo_utrnet_offline.py \
  --line outputs/utrnet_line_crops/current_1.png \
  --line outputs/utrnet_line_crops/current_2.png \
  --line outputs/utrnet_line_crops/permanent_1.png \
  --line outputs/utrnet_line_crops/permanent_2.png \
  --img-width 320 --threads 2
```

The output now also includes `OFFLINE GEO CROSS-ADDRESS REVIEW`.
Only known filenames `current_<number>.png` and `permanent_<number>.png`
are grouped. It reports presence/mismatch of OCR Chak digits without
printing their values by default, and checks *unverified* reference
relationships district-tehsil and district-post-office within each group.

To display actual *private* OCR digits and spelling suggestions on-device,
append `--show-text`, but redact before sharing the output.

**Mismatch ≠ proven error.** Current and permanent addresses can legitimately
differ. The script NEVER fills/copies a word, district or Chak number from one
address to the other. Even if the same value is recognized in both addresses,
each original crop must still be visually checked.

## 3. Add a private verified locality not found in reference dataset

The public reference contains 113 sample localities; it is not a complete
village/colony gazetteer. To add a missing place *after checking the original
image yourself*:

```bash
python geo_local_names.py add
```

You will be prompted for:

1. Exact standalone Urdu place-name spelling (not full personal address).
2. Optional district, **ONLY if independently verified from the card**;
   otherwise press Enter to leave it unknown.
3. Type uppercase `YES` after checking the original image.
4. Type uppercase `ADD` for explicit private on-device persistence.

The new locally operator-confirmed spelling participates in
`geo_match.suggestions(..., "locality")` and thus future
`geo_utrnet_offline.py` OCR reviews.

```bash
python geo_local_names.py count
```

### Separate database and provenance

- Public generated references: `outputs/geo/pakistan_geo.sqlite3`
- Operator-approved name-only lexicon:
  `outputs/geo/verified_local_names.sqlite3`

Both stay inside Termux app storage, ignored by Git. Rebuilding the
public gazetteer leaves the private local lexicon intact. Nothing gets
uploaded or committed to GitHub. Adding a name only verifies a spelling
as seen on an image, **not** the official location or CNIC address. The
tool refuses digits and full comma-separated addresses.

## 4. Explicit record approval (only after image inspection)

```bash
python geo_review.py
```

In this phase, the review wizard is still a separate manual terminal process;
there is no automatic accepted-address saving or GUI. An optional
`--save` requires separate per-field `YES` and final `SAVE` and writes
only to ignored local device storage.

## Important limits

- Reference tables are user-provided, unverified and may be out of date.
- String similarity of 1.000 after removing spaces is **NOT** OCR accuracy
  or probability.
- No geo relationship determines the correct Chak number.
- The CLI reports candidates rather than auto-filling the production system.
- UTRNet is licensed for noncommercial research. Do not integrate in
  production or commercial software without proper permission.
