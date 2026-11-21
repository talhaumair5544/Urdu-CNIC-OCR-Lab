# Offline Geo-Aware Urdu OCR — Phase 1 (Android Termux)

**Independent repository:** `talhaumair5544/Urdu-CNIC-OCR-Lab` on `main`.
**DO NOT modify SecureEntry production, Windows EXE or its database.**

## Why mobile SQLite works without installing SQL Server

Android Termux Python has SQLite bundled as the standard-library `sqlite3`
module. We use a *single local database file*; no background SQL server,
port, password, app, online API, paid database, or separate MySQL/PostgreSQL
installation is needed. Optionally, `pkg install sqlite` provides the SQLite
terminal browser, but **the OCR project does not require that extra package**.

## Source-provenance import: all five supplied Markdown tables

These exact files have already been saved in GitHub as *unverified user
reference data* under `reference/source/`. The builder reads them as-is.

| Filename | Original source rows | SQLite structure |
|---|---:|---|
| `district_tehsil.md` | 164 | districts + tehsils, preserving hierarchy |
| `cnic_prefixes.md` | 136 | historical 3-digit registration prefix hints |
| `chak_suffixes.md` | 48 | suffixes + multiple Urdu alias variants |
| `locality_names.md` | 113 | locality/city Urdu and English names |
| `post_offices.md` | 98 | district office groups + individual post offices |

In addition, the supplied 8 one-digit registration-region codes are imported
into a separate table, **not into the address fields**. The exact counts
of individual tehsils, suffix aliases and post offices are printed by the
builder and calculated from the source tables.

**The reference tables are NOT NADRA-verified or a certified current map.**
They contain potentially historical district labels, ambiguous canal suffixes
and incomplete locality coverage. No city/village is invented, and no
registration prefix may be used to determine or replace the person's
current/permanent address. Full 13-digit CNIC numbers are never needed.

## One-paste Termux startup

```bash
cd ~/Urdu-CNIC-OCR-Lab && git pull --ff-only && bash scripts/start_geo_offline_termux.sh
```

The Git pull requires internet once to obtain the **code and public
references**. SQLite creation, tests, fuzzy matching and reviews are
**entirely offline** afterward.

Database is built locally:

```
~/Urdu-CNIC-OCR-Lab/outputs/geo/pakistan_geo.sqlite3
```

`outputs/` and `*.sqlite3` are `.gitignore`-excluded. No private OCR
output, CNIC number or image goes into GitHub.

## Normalized spelling suggestions — never auto-correct

```bash
python geo_match.py --word "بماولنگر" --kind district
python geo_match.py --word "چشتیاں" --kind tehsil --district "بہاولنگر"
python geo_match.py --word "ڈامرانوالہ" --kind post_office --district "بہاولنگر"
python geo_match.py --word "مراد" --kind chak_suffix
```

SQLite stores the original Urdu spellings plus a normalized index. The
Python `difflib.SequenceMatcher` similarity is ONLY a name-match score,
not model OCR confidence and not a probability that the place is correct.

Optional `--district` is operator-provided **after looking at the card**.
Never supply a district derived from a CNIC registration code as evidence of
the address.

## Scan existing OCR TEXT (not image) against reference data

To see how geography helps the OCR output (synthetic example):

```bash
python geo_scan.py --demo
```

Or paste your existing local OCR address text without leaving it in shell
history:

```bash
python geo_scan.py --stdin
```

On the phone terminal, paste one Urdu OCR line when prompted. It attempts to
recognize `ضلع`, `تحصیل`, `ڈاک خانہ`, `نمبر` (Chak), and `مراد`-style
suffix candidates. Every observation has an image-verification flag.
The scanner may miss mislabeled text; it is a conservative reference aid.

**CRITICAL:** Original OCR `114` must NOT be changed to `174` merely
because a geographical example says `174 مراد`. Only the original image
and explicit operator review can establish the right digits.

## Interactive manual approval gate

```bash
python geo_review.py
```

1. Select current or permanent address (keep them separate).
2. Enter each OCR-observed field (district, tehsil, locality, post office,
   Chak suffix and Chak number). Press Enter to skip unknown fields.
3. For a matched place name, choose a numbered **suggestion** or 0 to keep
   the unchanged OCR spelling.
4. Look at the original CNIC image and type `YES` for **every** entered
   field. Declining any field ends the review without saving.
5. By default the result is an in-memory terminal preview; **NO FILE SAVED**.

Only if a user explicitly wants local storage:

```bash
python geo_review.py --save
```

After every field has been manually verified, the command still requires a
final literal `SAVE`. Only then are the reviewed field values saved to
`outputs/geo/approved/geo_review_*.json` with owner-only file permissions.
These private files stay on the device and are git-ignored. Do not upload them.

This phase does **not** yet join image detection, OCR engines and this reviewer
into a single automatic scanning GUI. It integrates with **existing OCR text**
and requires explicit human approval for corrections. That is intentional
because no tested model has yet achieved acceptable CNIC digit accuracy.

## Useful checks

```bash
python geo_sqlite.py stats
python -m unittest discover -s tests -p 'test_geo*.py' -v
```

Use `python -c "import sqlite3; print(sqlite3.sqlite_version)"` to check
Termux SQLite availability. No model weights are needed for geo-data tests.

## Research/compliance guardrails

- Original OCR output is never silently replaced.
- Potential geographic corrections require image verification.
- Even a perfect match to a place name is not proof of a complete address.
- Partial/missing locality names remain unknown; do not fabricate.
- Do not assume province, district, tehsil, Chak number or residence from
  first 1/3/5 digits of a CNIC.
- All tests use public place-name vocabulary or synthetic numerals, never
  a person's private CNIC sample.
- This project never changes `talhaumair5544/SecureEntry-Control-System`.
