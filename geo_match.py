#!/usr/bin/env python3
"""Offline SQLite-backed Urdu geo-name fuzzy suggestions, NEVER auto-correction.

District context must come from operator's verified image reading, NOT from a
CNIC prefix. A fuzzy similarity ratio is not OCR confidence and cannot by
itself establish the person's address.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from difflib import SequenceMatcher
import json
from pathlib import Path
import sqlite3

from geo_sqlite import DEFAULT_DB
from geo_local_names import local_candidates
from reference_lookup import normalize

KINDS = ("district", "tehsil", "locality", "post_office", "chak_suffix")


def compact(value: str) -> str:
    return "".join(normalize(value).split())


def ratio(source: str, candidate: str) -> float:
    """Compare Urdu glyph strings with and without OCR-inserted spaces."""
    source_n = normalize(source)
    candidate_n = normalize(candidate)
    if not source_n or not candidate_n:
        return 0.0
    a, b = compact(source), compact(candidate)
    if not a or not b or min(len(a), len(b)) / max(len(a), len(b)) < 0.65:
        return 0.0
    return max(
        SequenceMatcher(None, source_n, candidate_n, autojunk=False).ratio(),
        SequenceMatcher(None, a, b, autojunk=False).ratio(),
    )


def _collect(conn: sqlite3.Connection, kind: str) -> list[dict]:
    """Source-aligned original spellings; joins keep geography relationships."""
    if kind == "district":
        data = conn.execute(
            "SELECT d.name, d.province, d.name, d.source_file FROM districts d"
        )
    elif kind == "tehsil":
        data = conn.execute(
            "SELECT t.name, d.province, d.name, t.source_file "
            "FROM tehsils t JOIN districts d ON d.id=t.district_id"
        )
    elif kind == "locality":
        data = conn.execute(
            "SELECT name, region, district_label, source_file FROM localities"
        )
    elif kind == "post_office":
        data = conn.execute(
            "SELECT o.name, g.province, g.district_label, g.source_file "
            "FROM post_offices o JOIN post_office_groups g ON g.id=o.group_id"
        )
    elif kind == "chak_suffix":
        data = conn.execute(
            "SELECT a.alias, s.category, s.areas, s.source_file "
            "FROM chak_aliases a JOIN chak_suffixes s ON s.id=a.suffix_id"
        )
    else:
        raise ValueError(f"Unsupported place-name kind: {kind}")
    return [
        {"candidate": text, "region": region, "district_context": district,
         "reference_source": source}
        for text, region, district, source in data.fetchall()
    ]


def suggestions(
    word: str, kind: str = "district", district: str | None = None,
    db: Path = DEFAULT_DB, threshold: float = 0.65, limit: int = 5,
) -> list[dict]:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of: {', '.join(KINDS)}")
    if not 0 <= threshold <= 1 or not 1 <= limit <= 30:
        raise ValueError("Threshold must be 0..1 and limit 1..30")
    text = normalize(word)
    if len(compact(text)) < 3:
        return []
    path = Path(db).resolve()
    if not path.is_file():
        raise FileNotFoundError("Build local database first: python geo_sqlite.py init")
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as conn:
        entries = _collect(conn, kind)
    # Private operator-confirmed place names live in a separate, ignored DB;
    # rebuilding the public gazetteer cannot delete them.
    entries.extend(local_candidates(kind, path))
    matches = []
    # A supplied district context can filter post offices, tehsils, cities.
    # It must be visually confirmed and is NEVER derived from CNIC digits.
    contextual = normalize(district) if district else ""
    for item in entries:
        if contextual and kind in ("tehsil", "post_office", "locality"):
            candidate_district = normalize(item["district_context"])
            if candidate_district != contextual:
                continue
        score = ratio(word, item["candidate"])
        if score < threshold:
            continue
        matches.append({
            "ocr_original": word,
            "candidate": item["candidate"],
            "kind": kind,
            "similarity_not_ocr_confidence": round(score, 4),
            "district_context": item["district_context"],
            "reference_source": item["reference_source"],
            "data_officially_verified": False,
            "operator_must_verify_original_image": True,
            "will_not_change_raw_ocr": True,
        })
    # Same name can exist in different districts; retain context in dedupe.
    seen = set()
    output = []
    for item in sorted(
        matches,
        key=lambda x: (-x["similarity_not_ocr_confidence"], x["candidate"]),
    ):
        signature = (normalize(item["candidate"]), normalize(item["district_context"]))
        if signature in seen:
            continue
        seen.add(signature)
        output.append(item)
        if len(output) >= limit:
            break
    return output


def main():
    p = argparse.ArgumentParser(
        description="Offline fuzzy Urdu geo candidate matches; no automatic corrections"
    )
    p.add_argument("--word", required=True, help="A single OCR place name, not full CNIC")
    p.add_argument("--kind", choices=KINDS, default="district")
    p.add_argument("--district", help="OPTIONAL district visually verified from source image")
    p.add_argument("--threshold", type=float, default=0.65)
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    a = p.parse_args()
    found = suggestions(a.word, a.kind, district=a.district,
                        db=a.db, threshold=a.threshold, limit=a.limit)
    print(json.dumps({
        "original_unmodified": a.word,
        "kind": a.kind,
        "district_context_is_image_verified_only": a.district,
        "suggestions_for_review": found,
        "no_automatic_address_or_digit_changes": True,
        "reference_authoritative": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
