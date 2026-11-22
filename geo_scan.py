#!/usr/bin/env python3
"""Scan an existing OCR *text* line against the offline SQLite geo references.

This does not run recognition, upload images, write private OCR logs, or
automatically replace words/digits. It can flag observed district, tehsil,
post office and Chak suffix candidates. Even an exact database match does NOT
prove the address or a Chak number is correct.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

from geo_match import suggestions
from geo_sqlite import DEFAULT_DB
from reference_lookup import normalize

# This is a deliberately small dictionary of common OCR label variants,
# NOT evidence that the subsequent place name is correct.
LABELS = {
    "district": re.compile(r"(?:ضلع|صلع|ظلع)\s+(.+)"),
    "tehsil": re.compile(r"(?:تحصیل|تخصیل|محصیل|حصیل)\s+(.+)"),
    "post_office": re.compile(r"(?:ڈاک\S*|ڈاك\S*|داک\S*|فاک\S*)\s+(?:خانہ|خانه|خائہ|خان)\s+(.+)"),
}
CHAK_RE = re.compile(
    r"(?:چک\s*)?(?:نمبر|نبر|نمر)\s*([0-9۰-۹٠-٩]{1,6})\s*([\u0600-\u06ff]+)?"
)
LOCALITY_RE = re.compile(r"(?:بستی|بسستی|ببستی|لبتی|کالونی|کالوفی)\s+(.+)")


def scan_ocr_text(raw: str, db: Path = DEFAULT_DB, limit: int = 3) -> dict:
    if not 1 <= limit <= 10:
        raise ValueError("Limit must be 1..10")
    if not raw.strip():
        raise ValueError("OCR text cannot be empty")
    if len(raw) > 5000:
        raise ValueError("OCR text too long; use a single address region")
    found = []
    for segment in re.split(r"[،,؛;:\n]+", raw):
        piece = " ".join(segment.split())
        if not piece:
            continue
        for kind, pattern in LABELS.items():
            match = pattern.search(piece)
            if not match:
                continue
            observed = match.group(1).strip()
            # If a later field label is joined without punctuation, stop there.
            observed = re.split(
                r"\s+(?=ضلع|صلع|ظلع|تحصیل|تخصیل|چک|نمبر|ڈاک)",
                observed, maxsplit=1,
            )[0].strip()
            if not observed:
                continue
            found.append({
                "field": kind, "observed_ocr": observed,
                "review_candidates": suggestions(
                    observed, kind, db=db, threshold=0.60, limit=limit
                ),
                "requires_image_verification": True,
            })
        num = CHAK_RE.search(piece)
        if num:
            digits = normalize(num.group(1))
            found.append({
                "field": "chak_number", "observed_ocr": digits,
                "review_candidates": [],
                "number_never_changed_by_geo_data": True,
                "requires_image_verification": True,
            })
            suffix = num.group(2)
            if suffix:
                found.append({
                    "field": "chak_suffix", "observed_ocr": suffix,
                    "review_candidates": suggestions(
                        suffix, "chak_suffix", db=db,
                        threshold=0.60, limit=limit
                    ),
                    "requires_image_verification": True,
                })
        locality = LOCALITY_RE.search(piece)
        if locality:
            observed = locality.group(1)
            observed = re.split(r"\s+(?=ڈاک|ڈاك|داک|فاک)", observed)[0].strip()
            if observed:
                found.append({
                    "field": "locality", "observed_ocr": observed,
                    "review_candidates": suggestions(
                        observed, "locality", db=db,
                        threshold=0.60, limit=limit
                    ),
                    "requires_image_verification": True,
                })
    return {
        "original_ocr_unchanged": raw,
        "detected_observations": found,
        "geo_sources_officially_verified": False,
        "no_automatic_changes": True,
        "requires_human_image_verification": True,
        "cnic_prefix_never_used_to_infer_address": True,
    }


def main() -> int:
    p = argparse.ArgumentParser(
        description="Review OCR text against offline Pakistan geo SQLite; no auto correction"
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--stdin", action="store_true",
                       help="Read OCR text from terminal/stdin without placing it in shell history")
    group.add_argument("--demo", action="store_true",
                       help="Use synthetic example (not a real person's address)")
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--limit", type=int, default=3)
    args = p.parse_args()
    if args.demo:
        text = "چک نمبر 999 مراد، تخصیل چشتیاں، ضلع بماولنگر"
    elif sys.stdin.isatty():
        text = input("Paste ONE raw OCR Urdu address line (no full CNIC number): ")
    else:
        text = sys.stdin.read()
    try:
        report = scan_ocr_text(text, db=args.db, limit=args.limit)
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("REVIEW ONLY: no image, private text, corrections or files uploaded/saved.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
