#!/usr/bin/env python3
"""Private, offline, explicitly approved Urdu CNIC geographic field review.

No CNIC number, name, OCR photo or address is sent to the Internet.
Defaults to IN-MEMORY PREVIEW ONLY. --save writes a local ignored review JSON
only after positive manual approval of EACH observed field and a final SAVE.
No automatic OCR changes; no CNIC-prefix-based address prediction.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

from geo_match import suggestions
from geo_sqlite import DEFAULT_DB

FIELDS = (
    ("district", "District / ضلع"),
    ("tehsil", "Tehsil / تحصیل"),
    ("locality", "Locality / بستی یا کالونی"),
    ("post_office", "Post Office / ڈاک خانہ"),
    ("chak_suffix", "Chak suffix / چک لاحقہ (مثلاً مراد)"),
    ("chak_number", "Chak number / چک نمبر (digits must match image)"),
)


def choose_from_candidates(kind: str, original: str, confirmed_district: str | None,
                           db: Path, input_func=input, output_func=print) -> str:
    """Suggest only; the user chooses, always after reading the CNIC IMAGE."""
    if kind == "chak_number":
        output_func("NUMBERS NEVER AUTO-CORRECTED. Re-check every digit in the original image.")
        return original
    context = confirmed_district if kind in ("tehsil", "locality", "post_office") else None
    proposed = suggestions(original, kind, db=db, district=context)
    output_func(f"  Original OCR: {original}")
    if not proposed:
        output_func("  No matching reference found. Leave raw OCR; manually inspect.")
        return original
    for i, entry in enumerate(proposed, 1):
        output_func(
            f"  [{i}] {entry['candidate']}  "
            f"(similarity {entry['similarity_not_ocr_confidence']:.2f}; "
            f"reference unverified; region: {entry['district_context']})"
        )
    output_func("  [0] Keep the original OCR text unchanged")
    selected = input_func("Choose candidate number (0 = unchanged): ").strip()
    if selected == "0" or selected == "":
        return original
    if not selected.isdigit() or not 1 <= int(selected) <= len(proposed):
        raise ValueError("Invalid selection. Review cancelled; nothing saved.")
    return proposed[int(selected) - 1]["candidate"]


def interactive_review(db: Path = DEFAULT_DB, save: bool = False,
                       input_func=input, output_func=print,
                       save_root: Path | None = None) -> dict:
    if not db.is_file():
        raise FileNotFoundError("First run: python geo_sqlite.py init")
    output_func("OFFLINE CNIC GEO REVIEW — reference data are NOT officially verified.")
    output_func("Look at the original card image for every field and numeric digit.")
    output_func("Type only address parts; do NOT type the person's name or full CNIC.")
    output_func("Press Enter to skip a missing field. Nothing auto-corrected.")
    addr = input_func("Address type (current/permanent): ").strip().lower()
    if addr not in ("current", "permanent"):
        raise ValueError("Type current or permanent. Review cancelled.")
    approval = {}
    verified_district = None
    for kind, label in FIELDS:
        raw = input_func(f"Raw OCR {label} (Enter to skip): ").strip()
        if not raw:
            continue
        candidate = choose_from_candidates(
            kind, raw, verified_district, db,
            input_func=input_func, output_func=output_func,
        )
        output_func(f"  REVIEW: original={raw!r} ; proposed={candidate!r}")
        output_func("  Inspect original CNIC image; especially original numeric digits.")
        check = input_func("Type YES only if image confirms the proposed value: ").strip()
        if check != "YES":
            raise ValueError("Unverified field: review stopped. Nothing saved.")
        approval[kind] = {
            "ocr_original": raw,
            "human_verified_value": candidate,
            "human_verified_against_original_image": True,
            "reference_only_not_authoritative": True,
            "was_modified": candidate != raw,
        }
        if kind == "district":
            verified_district = candidate
    if not approval:
        raise ValueError("No fields entered; review cancelled.")
    result = {
        "address_type": addr,
        "source": "explicit_human_verification_of_original_image",
        "geo_tables_are_unverified": True,
        "no_cnic_prefix_inferred_address": True,
        "fields": approval,
    }
    output_func(json.dumps(result, ensure_ascii=False, indent=2))
    if not save:
        output_func("PREVIEW ONLY. NO FILE SAVED. Use --save only if local persistence is required.")
        return result
    output_func("PRIVACY: --save writes field values to private Android app storage.")
    confirm = input_func("Type SAVE to persist only these manually verified values: ").strip()
    if confirm != "SAVE":
        raise ValueError("Save not approved. Nothing saved.")
    outdir = Path(save_root) if save_root is not None else db.parent / "approved"
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / ("geo_review_" +
                     datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") +
                     "_" + uuid4().hex[:12] + ".json")
    # Exclusive create with owner-only file permissions, no overwriting.
    handle = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(handle, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    output_func(f"SAVED LOCAL REVIEW FILE: {path}")
    output_func("Private file stays under ignored outputs/ and is not uploaded.")
    return result


def main() -> int:
    p = argparse.ArgumentParser(
        description="Offline operator-approved Urdu geographic fields, no automatic fixes"
    )
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--save", action="store_true",
                   help="Optional local JSON ONLY after per-field YES and final SAVE")
    a = p.parse_args()
    try:
        interactive_review(a.db, a.save)
    except (ValueError, FileNotFoundError, EOFError, KeyboardInterrupt) as exc:
        print(f"REVIEW NOT SAVED: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
