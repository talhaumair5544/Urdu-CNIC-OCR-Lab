#!/usr/bin/env python3
"""Private and offline locality lexicon separate from rebuildable public geo SQLite.

Only explicit operator-confirmed single place names may be persisted. No
personal IDs, complete CNIC addresses, images or remote requests. A name
confirmed from a card is a spelling hint, NOT officially verified geography.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import re
from pathlib import Path
import sqlite3
import sys

from geo_sqlite import DEFAULT_DB
from reference_lookup import normalize

TABLE_SQL = """
CREATE TABLE IF NOT EXISTS locally_confirmed_names (
  id INTEGER PRIMARY KEY,
  kind TEXT NOT NULL CHECK (kind='locality'),
  original_name TEXT NOT NULL,
  normalized_name TEXT NOT NULL,
  district_name TEXT NOT NULL,
  operator_confirmed_from_image INTEGER NOT NULL CHECK(operator_confirmed_from_image=1),
  verified_by_government INTEGER NOT NULL DEFAULT 0,
  created_utc TEXT NOT NULL,
  UNIQUE(kind,normalized_name,district_name)
);
CREATE INDEX IF NOT EXISTS local_names_normalized_idx
ON locally_confirmed_names(kind,normalized_name);
"""


def local_db_for(main_db: Path = DEFAULT_DB) -> Path:
    return Path(main_db).parent / "verified_local_names.sqlite3"


def validate_single_place(value: str, label: str) -> str:
    result = " ".join(value.split())
    if not 3 <= len(result) <= 90:
        raise ValueError(f"{label}: use one place name of 3..90 characters")
    if any(x in result for x in ("\n", "\r", "،", ",", ";", "|", "/", "\\")):
        raise ValueError(f"{label}: only ONE name, no separators/address lines")
    if re.search(r"[0-9۰-۹٠-٩]", result):
        raise ValueError(f"{label}: digits not allowed (no CNIC or Chak number)")
    if not re.search(r"[\u0600-\u06ff]", result):
        raise ValueError(f"{label}: Urdu text required")
    if re.search(r"\b(?:[0-9]{5}|[0-9]{13})\b", result):
        raise ValueError(f"{label}: identity numbers are not allowed")
    return result


def add_confirmed(name: str, district: str = "", main_db: Path = DEFAULT_DB,
                  operator_confirmed: bool = False) -> Path:
    """Only human-approved local name; never infer a place from OCR alone."""
    if not operator_confirmed:
        raise ValueError("Original-image confirmation required; nothing saved")
    if not Path(main_db).is_file():
        raise FileNotFoundError("Build offline geo SQLite first: python geo_sqlite.py init")
    name = validate_single_place(name, "Locality")
    district = validate_single_place(district, "District") if district else ""
    local_file = local_db_for(main_db)
    local_file.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(local_file)) as conn:
        with conn:
            conn.executescript(TABLE_SQL)
            conn.execute(
                "INSERT OR IGNORE INTO locally_confirmed_names"
                "(kind,original_name,normalized_name,district_name,"
                "operator_confirmed_from_image,created_utc) VALUES(?,?,?,?,1,?)",
                ("locality", name, normalize(name), district,
                 datetime.now(timezone.utc).isoformat()),
            )
    return local_file


def local_candidates(kind: str, main_db: Path = DEFAULT_DB) -> list[dict]:
    """Read optional separate private lexicon without creating it on reads."""
    if kind != "locality":
        return []
    path = local_db_for(main_db)
    if not path.is_file():
        return []
    with closing(sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)) as conn:
        return [
            {"candidate": name, "region": "locally_confirmed_spelling_only",
             "district_context": district,
             "reference_source": "local_device_operator_verified_not_official"}
            for name, district in conn.execute(
                "SELECT original_name,district_name "
                "FROM locally_confirmed_names WHERE kind=?",
                ("locality",),
            ).fetchall()
        ]


def main() -> int:
    p = argparse.ArgumentParser(description="Store operator-confirmed locality names offline")
    p.add_argument("action", choices=("add", "count"))
    p.add_argument("--db", type=Path, default=DEFAULT_DB,
                   help="Primary generated geo database (local lexicon stored BESIDE it)")
    args = p.parse_args()
    if args.action == "count":
        entries = local_candidates("locality", args.db)
        print(f"Locally confirmed locality names: {len(entries)}")
        print("Names stay on-device; no address or CNIC is transmitted.")
        return 0
    try:
        print("PRIVATE LOCALITY DICTIONARY: only one place name, no full address or CNIC.")
        name = input("Urdu locality spelling VERIFIED on the original card: ").strip()
        district = input("OPTIONAL district seen on card (Enter if not verified): ").strip()
        name = validate_single_place(name, "Locality")
        if district:
            district = validate_single_place(district, "District")
        print("Storing only a place-name spelling (not the person's identity).")
        print("This is NOT a government-approved geographic fact.")
        if input("Type YES if image was checked and spelling is correct: ").strip() != "YES":
            raise ValueError("Operator did not confirm original image")
        if input("Type ADD to save on this mobile only: ").strip() != "ADD":
            raise ValueError("Not saved")
        path = add_confirmed(name, district, main_db=args.db, operator_confirmed=True)
        print("OFFLINE LOCAL DICTIONARY UPDATED:", path)
        print("No files changed in GitHub, no private image uploaded.")
        return 0
    except (ValueError, FileNotFoundError, KeyboardInterrupt, EOFError) as exc:
        print("NO LOCALITY SAVED:", exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
